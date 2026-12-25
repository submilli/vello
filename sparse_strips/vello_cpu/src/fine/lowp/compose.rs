// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::fine::Splat4thExt;
use crate::peniko::{BlendMode, Compose};
use crate::util::NormalizedMulExt;
use vello_common::fearless_simd::*;
use vello_common::util::Div255Ext;

pub(crate) trait ComposeExt {
    fn compose<S: Simd>(
        &self,
        simd: S,
        src_c: u8x32<S>,
        bg_c: u8x32<S>,
        alpha_mask: Option<u8x32<S>>,
    ) -> u8x32<S>;
}

impl ComposeExt for BlendMode {
    fn compose<S: Simd>(
        &self,
        simd: S,
        src_c: u8x32<S>,
        bg_c: u8x32<S>,
        alpha_mask: Option<u8x32<S>>,
    ) -> u8x32<S> {
        simd.vectorize(
            #[inline(always)]
            || compose_inner(*self, simd, src_c, bg_c, alpha_mask),
        )
    }
}

#[inline(always)]
fn compose_inner<S: Simd>(
    blend_mode: BlendMode,
    simd: S,
    src_c: u8x32<S>,
    bg_c: u8x32<S>,
    alpha_mask: Option<u8x32<S>>,
) -> u8x32<S> {
    let mut res = match blend_mode.compose {
        Compose::SrcOver => SrcOver::compose(simd, src_c, bg_c),
        Compose::Clear => Clear::compose(simd, src_c, bg_c),
        Compose::Copy => Copy::compose(simd, src_c, bg_c),
        Compose::DestOver => DestOver::compose(simd, src_c, bg_c),
        Compose::Dest => Dest::compose(simd, src_c, bg_c),
        Compose::SrcIn => source_in(simd, src_c, bg_c),
        Compose::DestIn => DestIn::compose(simd, src_c, bg_c),
        Compose::SrcOut => SrcOut::compose(simd, src_c, bg_c),
        Compose::DestOut => DestOut::compose(simd, src_c, bg_c),
        Compose::SrcAtop => SrcAtop::compose(simd, src_c, bg_c),
        Compose::DestAtop => DestAtop::compose(simd, src_c, bg_c),
        Compose::Xor => Xor::compose(simd, src_c, bg_c),
        Compose::Plus => Plus::compose(simd, src_c, bg_c),
        // Have not been able to find a formula for this, so just fallback to Plus.
        Compose::PlusLighter => Plus::compose(simd, src_c, bg_c),
    };

    if let Some(alpha_mask) = alpha_mask {
        let alpha_mask_inv = 255 - alpha_mask;
        let p1 = simd.widen_u8x32(alpha_mask) * simd.widen_u8x32(res);
        let p2 = simd.widen_u8x32(alpha_mask_inv) * simd.widen_u8x32(bg_c);
        res = simd.narrow_u16x32((p1 + p2).div_255());
    }

    res
}

// Source-in scales every premultiplied channel by destination alpha.
// Round the product to the nearest byte as in Canvas. The approximate
// div_255 biases faint sources upward (127 × 127 gives 64 instead of 63).
#[inline(always)]
fn source_in<S: Simd>(simd: S, src: u8x32<S>, bg: u8x32<S>) -> u8x32<S> {
    let product = simd.widen_u8x32(src) * simd.widen_u8x32(bg.splat_4th());
    let biased = product + u16x32::splat(simd, 128);
    simd.narrow_u16x32((biased + (biased >> 8)) >> 8)
}

macro_rules! compose {
    ($name:ident, $fa:expr, $fb:expr, $sat:expr) => {
        struct $name;

        impl $name {
            #[inline(always)]
            fn compose<S: Simd>(simd: S, src_c: u8x32<S>, bg_c: u8x32<S>) -> u8x32<S> {
                let al_b = bg_c.splat_4th();
                let al_s = src_c.splat_4th();

                let fa = $fa(simd, al_s, al_b);
                let fb = $fb(simd, al_s, al_b);

                if $sat {
                    simd.narrow_u16x32(
                        (simd.widen_u8x32(src_c.normalized_mul(fa))
                            + simd.widen_u8x32(fb.normalized_mul(bg_c)))
                        .min(u16x32::splat(simd, 255))
                        .max(u16x32::splat(simd, 0)),
                    )
                } else {
                    src_c.normalized_mul(fa) + fb.normalized_mul(bg_c)
                }
            }
        }
    };
}

compose!(
    Clear,
    |simd, _, _| u8x32::splat(simd, 0),
    |simd, _, _| u8x32::splat(simd, 0),
    false
);
compose!(
    Copy,
    |simd, _, _| u8x32::splat(simd, 255),
    |simd, _, _| u8x32::splat(simd, 0),
    false
);
compose!(
    SrcOver,
    |simd, _, _| u8x32::splat(simd, 255),
    |_, al_s: u8x32<S>, _| 255 - al_s,
    false
);
compose!(
    DestOver,
    |_, _, al_b: u8x32<S>| 255 - al_b,
    |simd, _, _| u8x32::splat(simd, 255),
    false
);
compose!(
    Dest,
    |simd, _, _| u8x32::splat(simd, 0),
    |simd, _, _| u8x32::splat(simd, 255),
    false
);
compose!(
    Xor,
    |_, _, al_b: u8x32<S>| 255 - al_b,
    |_, al_s: u8x32<S>, _| 255 - al_s,
    false
);
compose!(
    DestIn,
    |simd, _, _| u8x32::splat(simd, 0),
    |_, al_s: u8x32<S>, _| al_s,
    false
);
compose!(
    SrcOut,
    |_, _, al_b: u8x32<S>| 255 - al_b,
    |simd, _, _| u8x32::splat(simd, 0),
    false
);
compose!(
    DestOut,
    |simd, _, _| u8x32::splat(simd, 0),
    |_, al_s: u8x32<S>, _| 255 - al_s,
    false
);
compose!(
    SrcAtop,
    |_, _, al_b: u8x32<S>| al_b,
    |_, al_s: u8x32<S>, _| 255 - al_s,
    false
);
compose!(
    DestAtop,
    |_, _, al_b: u8x32<S>| 255 - al_b,
    |_, al_s: u8x32<S>, _| al_s,
    false
);
compose!(
    Plus,
    |simd, _, _| u8x32::splat(simd, 255),
    |simd, _, _| u8x32::splat(simd, 255),
    true
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peniko::Mix;

    #[test]
    fn source_in_rounds_each_channel_by_destination_alpha() {
        let simd = Fallback::new();
        let mode = BlendMode::new(Mix::Normal, Compose::SrcIn);
        for alpha in 0..=255_u8 {
            let backdrop = u8x32::from_slice(simd, &[0, 0, 0, alpha].repeat(8));
            for start in (0..256).step_by(8) {
                let source: [u8; 32] = core::array::from_fn(|i| {
                    if i % 4 == 3 {
                        255
                    } else {
                        (start + i / 4) as u8
                    }
                });
                let result = mode.compose(simd, u8x32::from_slice(simd, &source), backdrop, None);
                let mut bytes = [0; 32];
                result.store_slice(&mut bytes);
                assert_eq!(
                    bytes,
                    source.map(|c| ((u16::from(c) * u16::from(alpha) + 127) / 255) as u8)
                );
            }
        }
    }
}
