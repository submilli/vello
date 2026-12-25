//! Compositing for direct RGBA storage where color channels may exceed alpha.
mod float_mix;
use crate::color::{AlphaColor, Srgb};
pub use float_mix::FloatMix;

/// Operation for one direct pixel. Source samples are premultiplied.
#[derive(Clone, Copy, Debug)]
pub enum Operation {
    /// Source over with fixed-point coverage.
    SourceOver,
    /// Destination over with coverage already rasterized.
    DestinationOver,
    /// Saturating sum with coverage already rasterized.
    Lighter,
    /// Screen with post-blend clipping.
    Screen,
    /// Integer blend, optionally retaining fractional filter overlap.
    Mix(DirectMix, bool),
    /// Floating blend with optional original solid foreground color.
    Floating(FloatMix, Option<AlphaColor<Srgb>>),
    /// Clear through the clip to opaque black before copying.
    Copy,
    /// Source in.
    SrcIn,
    /// Source out.
    SrcOut,
    /// Destination in.
    DestIn,
    /// Destination atop.
    DestAtop,
    /// Destination out.
    DestOut,
    /// Source atop.
    SrcAtop,
    /// Exclusive or.
    Xor,
}

impl Operation {
    /// Blend into direct storage and optionally composite over black through
    /// the same clip to restore opacity at the end of a group.
    pub fn blend(
        self,
        dst: &mut [u8; 4],
        pixel: crate::color::PremulRgba8,
        coverage: u8,
        restore: bool,
    ) {
        if let Self::Floating(mix, solid) = self {
            *dst = mix.blend(*dst, [pixel.r, pixel.g, pixel.b, pixel.a], solid, coverage);
        } else {
            self.blend_channels(dst, pixel, coverage);
        }
        if restore {
            dst[3] = interpolate(dst[3], 255, coverage);
        }
    }

    fn blend_channels(self, dst: &mut [u8; 4], pixel: crate::color::PremulRgba8, coverage: u8) {
        // Copy clears to opaque black through the clip before painting.
        if matches!(self, Self::Copy) {
            for (channel, black) in dst.iter_mut().zip([0, 0, 0, 255]) {
                *channel = interpolate(*channel, black, coverage);
            }
        }
        let alpha = dst[3];
        let rgba = [pixel.r, pixel.g, pixel.b, pixel.a];
        for (component, (channel, src)) in dst.iter_mut().zip(rgba).enumerate() {
            *channel = match self {
                Self::SourceOver => {
                    // Chrome truncates the destination term with an 8-bit
                    // fixed-point weight on direct source-over draws.
                    let covered = |value| (u16::from(value) * (u16::from(coverage) + 1)) >> 8;
                    let inverse = 256 - covered(pixel.a);
                    (covered(src) as u8)
                        .saturating_add(((u16::from(*channel) * inverse) >> 8) as u8)
                }
                Self::DestinationOver => channel.saturating_add(scale(src, 255 - alpha)),
                Self::Lighter => channel.saturating_add(src),
                Self::Screen => {
                    // Screen on premultiplied channels is S + D(1 - S),
                    // including alpha. Chrome clips the rounded result.
                    // https://www.w3.org/TR/compositing-1/#blendingscreen
                    let result = src + scale(*channel, 255 - src);
                    interpolate(*channel, result, coverage)
                }
                Self::Mix(mix, filtered) => mix.channel(
                    [*channel, alpha],
                    [src, pixel.a],
                    component == 3,
                    coverage,
                    filtered,
                ),
                Self::Floating(..) => {
                    unreachable!("floating blends process RGB together")
                }
                Self::DestOut | Self::SrcAtop | Self::Xor => {
                    // Apply the clip to the source before the Porter-Duff
                    // sum so both terms share a single rounding step.
                    let weight = match self {
                        Self::SrcAtop => alpha,
                        Self::Xor => 255 - alpha,
                        _ => 0, // destination-out
                    };
                    let sum = u32::from(scale(src, coverage)) * u32::from(weight)
                        + u32::from(*channel) * u32::from(255 - scale(pixel.a, coverage));
                    ((sum + 127) / 255).min(255) as u8
                }
                Self::Copy | Self::SrcIn | Self::SrcOut | Self::DestIn | Self::DestAtop => {
                    let result = match self {
                        Self::SrcIn => u16::from(scale(src, alpha)),
                        Self::SrcOut => u16::from(scale(src, 255 - alpha)),
                        Self::DestIn => u16::from(scale(*channel, pixel.a)),
                        Self::DestAtop => destination_atop(*channel, pixel.a, src, alpha),
                        _ => u16::from(src),
                    };
                    interpolate_wide(*channel, result, coverage)
                }
            };
        }
    }
}
fn interpolate(old: u8, new: u8, coverage: u8) -> u8 {
    interpolate_wide(old, u16::from(new), coverage)
}

/// Separable blend operators evaluated on integer channels.
#[derive(Clone, Copy, Debug)]
pub enum DirectMix {
    /// Multiply blend mode.
    Multiply,
    /// Darken blend mode.
    Darken,
    /// Overlay blend mode.
    Overlay,
    /// Hard light blend mode.
    HardLight,
    /// Lighten blend mode.
    Lighten,
    /// Difference blend mode.
    Difference,
    /// Exclusion blend mode.
    Exclusion,
}

impl DirectMix {
    // Premultiplied separable blends. Alpha always uses source-over.
    // https://www.w3.org/TR/compositing-1/#blendingseparable
    fn channel(
        self,
        [dst, dst_alpha]: [u8; 2],
        [src, src_alpha]: [u8; 2],
        alpha: bool,
        coverage: u8,
        filtered: bool,
    ) -> u8 {
        let [d, ad, s, asrc] = [dst, dst_alpha, src, src_alpha].map(i32::from);
        // Direct RGB can exceed its alpha, so the complements can be negative.
        let overlap = match self {
            Self::Lighten | Self::Difference | Self::Exclusion => {
                // Round the overlap before doubling it. On alpha both
                // products equal the product of alphas and count only once.
                let product = if matches!(self, Self::Exclusion) {
                    d * s
                } else {
                    (d * asrc).min(s * ad)
                };
                let factor = if alpha || matches!(self, Self::Lighten) {
                    1
                } else {
                    2
                };
                if filtered {
                    // Filter layers retain fractional overlap through clipping.
                    // All products fit in i32, even for straight ImageData RGB.
                    let delta = 255 * s - factor * product;
                    let sum = d * 65025 + i32::from(coverage) * delta;
                    return ((sum + 32512) / 65025).min(255) as u8;
                }
                let result = d + s - factor * ((product + 127) / 255);
                return clip_subtractive(dst, result as u16, coverage);
            }
            Self::Multiply => d * s,
            Self::Darken => (d * asrc).min(s * ad),
            Self::Overlay if 2 * d <= ad => 2 * d * s,
            Self::HardLight if 2 * s <= asrc => 2 * d * s,
            Self::Overlay | Self::HardLight => ad * asrc - 2 * (ad - d) * (asrc - s),
        };
        let sum = s * (255 - ad) + d * (255 - asrc) + overlap;
        interpolate_wide(dst, round_direct_sum(sum as u16), coverage)
    }
}

// Direct RGB can exceed 255 after subtraction. Chrome wraps the weighted
// sum and its divide-by-255 correction in 16 bits before saturating to a byte.
fn clip_subtractive(dst: u8, result: u16, coverage: u8) -> u8 {
    let weight = u32::from(coverage);
    let sum = (u32::from(dst) * (255 - weight) + u32::from(result) * weight) as u16;
    let correction = (u32::from(sum) + 128) >> 8;
    let corrected = sum.wrapping_add(correction as u16);
    ((u32::from(corrected) + 128) >> 8).min(255) as u8
}

// Chrome rounds the combined Porter-Duff numerator once. Direct RGB
// can exceed alpha, so both the sum and the divide-by-255 correction
// can wrap in a 16-bit lane. Preserve a rounded 256 until after clipping.
// https://www.w3.org/TR/compositing-1/#porterduffcompositingoperators_dstatop
fn destination_atop(dst: u8, src_alpha: u8, src: u8, dst_alpha: u8) -> u16 {
    let foreground = u16::from(dst) * u16::from(src_alpha);
    let background = u16::from(src) * u16::from(255 - dst_alpha);
    round_direct_sum(foreground.wrapping_add(background))
}

fn round_direct_sum(sum: u16) -> u16 {
    let corrected = sum.wrapping_add(sum >> 8);
    ((u32::from(corrected) + 128) >> 8) as u16
}

fn interpolate_wide(old: u8, new: u16, coverage: u8) -> u8 {
    let weight = u32::from(coverage);
    let sum = u32::from(old) * (255 - weight) + u32::from(new) * weight;
    ((sum + 127) / 255).min(255) as u8
}

fn scale(channel: u8, alpha: u8) -> u8 {
    interpolate(0, channel, alpha)
}

/// Clamp direct channels for publication as a premultiplied sample.
pub fn sample([r, g, b, a]: [u8; 4]) -> crate::color::PremulRgba8 {
    crate::color::PremulRgba8 {
        r: r.min(a),
        g: g.min(a),
        b: b.min(a),
        a,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn straight_channels_survive_until_publication() {
        let mut dst = [210, 100, 0, 0];
        Operation::SourceOver.blend(&mut dst, sample([20, 0, 40, 128]), 255, false);
        assert_eq!(dst, [125, 50, 40, 128]);
        Operation::DestOut.blend(&mut dst, sample([0, 0, 0, 128]), 128, true);
        assert_eq!(dst, [94, 37, 30, 176]);
        assert_eq!(sample([210, 100, 0, 0]).r, 0);
    }
    #[test]
    fn clipped_float_preserves_hidden_color() {
        let mut dst = [210, 100, 0, 0];
        Operation::Floating(FloatMix::SoftLight, None).blend(
            &mut dst,
            sample([64, 64, 64, 128]),
            128,
            false,
        );
        assert_eq!(dst, [242, 132, 32, 64]);
    }
}
