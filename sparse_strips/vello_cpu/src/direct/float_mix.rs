//! Direct `ImageData` blends that round only after applying the saved clip.
use crate::color::{AlphaColor, Srgb};

#[cfg(not(feature = "std"))]
use crate::kurbo::common::FloatFuncs as _;

/// Operators that preserve fractional channels until clipping.
#[derive(Clone, Copy, Debug)]
pub enum FloatMix {
    /// Dodge blend mode.
    Dodge,
    /// Burn blend mode.
    Burn,
    /// Soft light blend mode.
    SoftLight,
    /// Hue blend mode.
    Hue,
    /// Saturation blend mode.
    Saturation,
    /// Color blend mode.
    Color,
    /// Luminosity blend mode.
    Luminosity,
}

impl FloatMix {
    pub(super) fn blend(
        self,
        dest: [u8; 4],
        sample: [u8; 4],
        solid: Option<AlphaColor<Srgb>>,
        coverage: u8,
    ) -> [u8; 4] {
        if sample[3] == 0 || coverage == 0 {
            return dest;
        }
        // Raster alpha includes geometry coverage. Only the unfiltered
        // foreground retains the original solid paint's RGB.
        let a = f64::from(sample[3]);
        let ad = f64::from(dest[3]);
        let src = core::array::from_fn::<_, 3, _>(|i| {
            solid.map_or(f64::from(sample[i]), |c| f64::from(c.components[i]) * a)
        });
        let dst = [dest[0], dest[1], dest[2]];
        let overlap = match self {
            Self::Dodge => core::array::from_fn(|i| {
                let d = f64::from(dst[i]);
                if d == 0. {
                    0.
                } else if src[i] >= a {
                    ad * a
                } else {
                    a * ad.min(d * a / (a - src[i]))
                }
            }),
            Self::Burn => core::array::from_fn(|i| {
                let d = f64::from(dst[i]);
                if d == ad {
                    ad * a
                } else if src[i] == 0. {
                    0.
                } else {
                    a * (ad - ad.min((ad - d) * a / src[i]))
                }
            }),
            Self::SoftLight => {
                core::array::from_fn(|i| soft_light(f64::from(dst[i]), ad, src[i], a))
            }
            Self::Hue | Self::Saturation | Self::Color | Self::Luminosity => {
                let d = dst.map(|x| f32::from(x) * (1. / 255.) * (a / 255.) as f32);
                let s = src.map(|x| (x / 255.) as f32 * (ad / 255.) as f32);
                // Hue survives even when the direct backdrop has zero alpha.
                let (color, light) = match self {
                    Self::Hue => (
                        set_saturation(src.map(|x| x as f32), saturation(d)),
                        luminance(d),
                    ),
                    Self::Saturation => (set_saturation(d, saturation(s)), luminance(d)),
                    Self::Color => (s, luminance(d)),
                    _ => (d, luminance(s)),
                };
                set_luminance(color, light, (ad * a / 65025.) as f32).map(|x| f64::from(x) * 65025.)
            }
        };
        let composite = |d: u8, s: f64, product: f64| {
            let d = f64::from(d);
            let result = (s * (255. - ad) + d * (255. - a) + product) / 255.;
            (d + (result - d) * f64::from(coverage) / 255.).round() as u8
        };
        let mut out = dest;
        for i in 0..3 {
            out[i] = composite(dst[i], src[i], overlap[i]);
        }
        out[3] = composite(dest[3], a, ad * a);
        out
    }
}

// https://www.w3.org/TR/compositing-1/#blendingsoftlight
fn soft_light(dst: f64, ad: f64, src: f64, a: f64) -> f64 {
    // Direct `ImageData` can have nonzero RGB at zero alpha.
    let x = if ad == 0. { 0. } else { dst / ad };
    let factor = if 2. * src <= a {
        dst * (1. - x)
    } else if 4. * dst <= ad {
        ((16. * x - 12.) * x + 4.) * dst - x * ad
    } else {
        (dst * ad).sqrt() - x * ad
    };
    dst * a + (2. * src - a) * factor
}

// https://www.w3.org/TR/compositing-1/#blendingnonseparable
fn luminance([r, g, b]: [f32; 3]) -> f32 {
    // The single rounding matters when the clip divisor is near zero.
    0.3 * r + 0.59_f32.mul_add(g, 0.11 * b)
}

fn range([r, g, b]: [f32; 3]) -> (f32, f32) {
    (r.min(g).min(b), r.max(g).max(b))
}

fn saturation(rgb: [f32; 3]) -> f32 {
    let (min, max) = range(rgb);
    max - min
}

fn set_saturation(rgb: [f32; 3], sat: f32) -> [f32; 3] {
    let (min, max) = range(rgb);
    if min == max {
        return [0.; 3];
    }
    rgb.map(|x| (x - min) * sat / (max - min))
}

fn set_luminance(rgb: [f32; 3], light: f32, limit: f32) -> [f32; 3] {
    let delta = light - luminance(rgb);
    let mut color = rgb.map(|x| x + delta);
    let l = luminance(color);
    let (min, max) = range(color);
    if min < 0. && l != min {
        color = color.map(|x| l + (x - l) * l / (l - min));
    }
    if max > limit && l != max {
        color = color.map(|x| l + (x - l) * (limit - l) / (max - l));
    }
    color
}
