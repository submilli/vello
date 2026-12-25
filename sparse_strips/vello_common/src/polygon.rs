// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Analytic coverage for straight antialiased fills.

use crate::flatten::Line;
#[cfg(not(feature = "std"))]
use crate::kurbo::common::FloatFuncs as _;
use crate::strip::Strip;
use crate::tile::Tile;
use alloc::vec::Vec;

/// Keep rectilinear paths on the same area calculation as the rectangle fast path.
pub(crate) fn prepare(lines: &mut Vec<Line>, height: u16) -> bool {
    if !lines.iter().any(|l| l.p0.x != l.p1.x && l.p0.y != l.p1.y) {
        return false;
    }
    lines.retain_mut(|line| clip_vertical(line, f32::from(height)));
    crate::stroke_rect::snap_edges(lines);
    true
}

// Intersect before rounding. Horizontal closing edges have zero winding,
// so clipping in Y doesn't require introducing new segments.
fn clip_vertical(line: &mut Line, bottom: f32) -> bool {
    let (a, b) = if line.p0.y <= line.p1.y {
        (&mut line.p0, &mut line.p1)
    } else {
        (&mut line.p1, &mut line.p0)
    };
    if a.y >= bottom || b.y <= 0.0 {
        return false;
    }
    if a.y < 0.0 || b.y > bottom {
        let slope = (f64::from(b.x) - f64::from(a.x)) / (f64::from(b.y) - f64::from(a.y));
        if a.y < 0.0 {
            a.x = (f64::from(a.x) - f64::from(a.y) * slope) as f32;
            a.y = 0.0;
        }
        if b.y > bottom {
            b.x = (f64::from(b.x) - (f64::from(b.y) - f64::from(bottom)) * slope) as f32;
            b.y = bottom;
        }
    }
    true
}

pub(crate) enum Scan {
    Single,
    Compound,
}

impl Scan {
    // Even a contour that disappears during clipping or snapping can
    // prevent the single convex contour fast path.
    pub(crate) fn from_contours(count: usize) -> Self {
        if count > 1 {
            Self::Compound
        } else {
            Self::Single
        }
    }

    pub(crate) fn finish_row(&self, lines: &mut Vec<Line>, strips: &[Strip], alphas: &mut [u8]) {
        // Horizontal edges mark tiles that need per-row coverage between the
        // sides. Only discard them after rasterization, when pairing slopes.
        lines.retain(|l| l.p0.y != l.p1.y);
        let lines = lines.as_mut_slice();
        match self {
            Self::Single => {
                if let [a, b] = lines {
                    finish_pair(*a, *b, false, strips, alphas);
                }
            }
            Self::Compound => {
                // After rendering, reuse the line buffer. Only update independent
                // spans whose pixel columns cannot share winding or coverage.
                if !lines.len().is_multiple_of(2) {
                    return;
                }
                lines.sort_unstable_by(|a, b| {
                    bounds(*a)
                        .0
                        .total_cmp(&bounds(*b).0)
                        .then_with(|| bounds(*a).1.total_cmp(&bounds(*b).1))
                });
                if lines
                    .windows(2)
                    .any(|w| bounds(w[0]).1.ceil() > bounds(w[1]).0.floor())
                {
                    return;
                }
                for pair in lines.as_chunks::<2>().0 {
                    if pair[0].p0.y != pair[1].p1.y || pair[0].p1.y != pair[1].p0.y {
                        return;
                    }
                }
                for pair in lines.as_chunks::<2>().0 {
                    finish_pair(pair[0], pair[1], true, strips, alphas);
                }
            }
        }
    }
}

fn bounds(l: Line) -> (f32, f32) {
    (l.p0.x.min(l.p1.x), l.p0.x.max(l.p1.x))
}

fn finish_pair(a: Line, b: Line, compound: bool, strips: &[Strip], alphas: &mut [u8]) {
    if a.p0.y != b.p1.y || a.p1.y != b.p0.y {
        return;
    }
    let y = a.p0.y.min(a.p1.y);
    let height = (a.p1.y - a.p0.y).abs();
    if height == 0.0 || y + height > y.floor() + 1.0 {
        return;
    }

    let (mut left, mut right) = (a, b);
    if bounds(left).0 > bounds(right).0 {
        core::mem::swap(&mut left, &mut right);
    }
    if bounds(left).1.ceil() > bounds(right).0.floor() {
        return;
    }
    for (edge, is_left) in [(left, true), (right, false)] {
        let (lo, hi) = bounds(edge);
        let x = lo.floor();
        if hi.ceil() - x != 2.0 || x < 0.0 || hi > f32::from(u16::MAX) {
            continue;
        }
        // Width squared times |dy/dx| gives twice the triangle area.
        // Truncate each factor to five fractional bits before multiplying.
        // The area half and conversion to 8-bit coverage leave a divisor
        // of 2 * 32^3 / 256 = 256.
        let triangle = |width: f32| {
            let w = (width * 32.0).floor();
            (w * w * (height / (hi - lo) * 32.0).floor() / 256.0) as u8
        };
        let full = (height * 255.0).round() as u8;
        let first = triangle(x + 1.0 - lo);
        let second = triangle(hi - x - 1.0);
        let pair = if compound && height == 0.75 {
            let top = if edge.p0.y == y { edge.p0.x } else { edge.p1.x };
            split_band(top - x, if top == lo { hi - lo } else { lo - hi }, is_left)
        } else if is_left {
            [first, full.saturating_sub(second)]
        } else {
            [full.saturating_sub(first), second]
        };
        for (offset, alpha) in [0_u16, 1].into_iter().zip(pair) {
            set_alpha(strips, alphas, x as u16 + offset, y as u16, alpha);
        }
    }
}

// Skia's general scan splits a three-quarter row into a quarter and
// a half. Advance signed 16.16 x separately so negative slopes round
// down at each step. Coordinates are relative to the two-column span.
fn split_band(top: f32, run: f32, left: bool) -> [u8; 2] {
    const ONE: i32 = 1 << 16;
    let mut x = (top * ONE as f32) as i32;
    let dx = (run * ONE as f32 / 0.75) as i32;
    let slope = (24.0 / run.abs()) as i32;
    let area = |width: i32| ((width >> 11).pow(2) * slope) >> 8;
    let mut result = [0; 2];
    for shift in [2, 1] {
        let end = x + (dx >> shift);
        let full = 256 >> shift;
        let (lo, hi) = (x.min(end), x.max(end));
        let coverage = if lo < ONE && hi > ONE {
            let a = area(ONE - lo);
            let b = area(hi - ONE);
            if left { [a, full - b] } else { [full - a, b] }
        } else {
            let mid = (lo + hi) >> 1;
            [0, ONE].map(|origin| {
                let w = (mid - origin).clamp(0, ONE);
                let width = if left { ONE - w } else { w };
                ((width >> 8) * full) >> 8
            })
        };
        for (sum, alpha) in result.iter_mut().zip(coverage) {
            *sum += alpha.clamp(0, full) as u8;
        }
        x = end;
    }
    result
}

fn set_alpha(strips: &[Strip], alphas: &mut [u8], x: u16, y: u16, alpha: u8) {
    let row = y / Tile::HEIGHT * Tile::HEIGHT;
    let end = strips.partition_point(|s| (s.y, s.x) <= (row, x));
    if end == 0 || end == strips.len() {
        return;
    }
    let strip = strips[end - 1];
    if strip.y != row || x - strip.x >= strip.width_to(&strips[end]) {
        return;
    }
    let index =
        strip.alpha_idx() + u32::from(x - strip.x) * u32::from(Tile::HEIGHT) + u32::from(y - row);
    if let Some(byte) = alphas.get_mut(index as usize) {
        *byte = alpha;
    }
}

#[cfg(test)]
mod tests {
    use crate::fearless_simd::Level;
    use crate::kurbo::{Affine, BezPath};
    use crate::peniko::Fill;
    use crate::strip_generator::{StripGenerator, StripStorage};

    #[test]
    fn skewed_band_covers_interior_tiles() {
        let mut path = BezPath::new();
        path.move_to((1.875, 1.25));
        path.line_to((15.875, 1.25));
        path.line_to((19.475, 13.25));
        path.line_to((5.475, 13.25));
        path.close_path();
        let mut storage = StripStorage::default();
        let mut generator = StripGenerator::new(20, 16, Level::baseline());
        generator.canvas = true;
        generator.generate_filled_path(
            path,
            Fill::NonZero,
            Affine::IDENTITY,
            None,
            &mut storage,
            None,
        );

        // Both boundary tile rows need per-pixel coverage between the sides.
        for (row, expected) in [(0, [0, 191, 255, 255]), (12, [255, 64, 0, 0])] {
            let column = 9;
            let pair = storage
                .strips
                .windows(2)
                .find(|pair| {
                    let strip = pair[0];
                    strip.y == row
                        && column >= strip.x
                        && column - strip.x < strip.width_to(&pair[1])
                })
                .expect("interior column has explicit coverage");
            let strip = pair[0];
            let start = strip.alpha_idx() as usize + usize::from(column - strip.x) * 4;
            assert_eq!(storage.alphas[start..start + 4], expected);
        }
    }

    #[test]
    fn compound_triangle_coverage() {
        for (transform, x, y, expected) in [
            (Affine::translate((0., 5.)), 0, 5, [163, 53]),
            (Affine::new([-1., 0., 0., 1., 10., 5.]), 8, 5, [53, 166]),
        ] {
            for (second_top, height) in [(0.125, 1.), (0., 0.01)] {
                let mut path = BezPath::new();
                for (start, top, h) in [(0., 0.125, 1.), (3., second_top, height)] {
                    path.move_to((start, top));
                    path.line_to((start + 2., top));
                    path.line_to((start, top + h));
                    path.close_path();
                }
                let mut storage = StripStorage::default();
                let mut generator = StripGenerator::new(11, 6, Level::baseline());
                generator.canvas = true;
                generator.generate_filled_path(
                    path,
                    Fill::NonZero,
                    transform,
                    None,
                    &mut storage,
                    None,
                );
                let sample = |column: u16| {
                    for pair in storage.strips.windows(2) {
                        let strip = pair[0];
                        if let Some(dx) = column.checked_sub(strip.x)
                            && dx < strip.width_to(&pair[1])
                        {
                            let i = strip.alpha_idx() as usize
                                + usize::from(dx) * 4
                                + usize::from(y - strip.y);
                            return storage.alphas[i];
                        }
                    }
                    0
                };
                let other = if x == 0 { 3 } else { 5 };
                assert_eq!([sample(x), sample(x + 1)], expected);
                assert_eq!(sample(x.min(other) + 2), 0);
                assert_eq!(
                    [sample(other), sample(other + 1)],
                    if height == 1. { expected } else { [0, 0] }
                );
            }
        }
    }
}
