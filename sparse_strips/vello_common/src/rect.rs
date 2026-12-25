// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Fast pixel-aligned rectangle rendering directly into strips.

use crate::kurbo::Rect;
#[cfg(not(feature = "std"))]
use crate::kurbo::common::FloatFuncs as _;
use crate::strip::Strip;
use crate::tile::Tile;
use alloc::vec::Vec;
use fearless_simd::*;

/// Coverage rules for the two Canvas rectangle operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanvasRect {
    /// Immediate fillRect, with fixed-point endpoints.
    Immediate,
    /// Single rectangular contour spanning at least three visible columns.
    WidePath,
}

/// Narrow contours use the ordinary analytic path scanner.
pub fn wide_canvas_path(bounds: Rect) -> bool {
    (bounds.x1 as f32).ceil() - (bounds.x0 as f32).floor() > 2.
}

/// Render a pixel-aligned rectangle directly into strips.
///
/// This bypasses the full path processing pipeline (flatten → tiles → strips)
/// by directly creating strip coverage data for the rectangle.
///
/// The rect bounds should already be clamped to the viewport.
pub fn render(level: Level, rect: Rect, strip_buf: &mut Vec<Strip>, alpha_buf: &mut Vec<u8>) {
    dispatch!(level, simd => render_impl(simd, rect, strip_buf, alpha_buf, None));
}

/// Canvas rounds both endpoints to a 1/256 pixel grid after clipping.
pub(crate) fn render_canvas(
    mode: CanvasRect,
    level: Level,
    rect: Rect,
    strip_buf: &mut Vec<Strip>,
    alpha_buf: &mut Vec<u8>,
) {
    if mode == CanvasRect::WidePath {
        dispatch!(level, simd => render_impl(simd, rect, strip_buf, alpha_buf, Some(mode)));
        return;
    }
    let snap = |x: f64| (x * 256.).round() / 256.;
    let rect = Rect::new(snap(rect.x0), snap(rect.y0), snap(rect.x1), snap(rect.y1));
    dispatch!(level, simd => render_impl(simd, rect, strip_buf, alpha_buf, Some(mode)));
}

/// Generates strip data for an axis-aligned rectangle.
///
/// # Strip layout strategy
///
/// Tile rows are classified into two kinds:
///
/// - **Edge rows** (top/bottom of rect): the rect boundary crosses partway
///   through the tile vertically, so individual pixels need per-cell alpha.
///   We emit a *single wide strip* spanning all tile columns, with alpha =
///   `x_alpha` * `y_alpha` (so the intersection of the alpha mask in each direction).
///
/// - **Interior rows**: every pixel in the tile has full vertical coverage,
///   so we only need to handle the left and right partial-column edges.
///   We emit a **left edge strip** (with its x-alpha mask) and, when the rect
///   spans more than one tile column, a **right edge strip** with `fill_gap =
///   true` so the renderer fills solid 0xFF between them.
///
/// The x-alpha masks for the left/right edge tiles are y-independent, so they
/// are precomputed once and reused across all interior rows.
#[inline(always)]
fn render_impl<S: Simd>(
    s: S,
    rect: Rect,
    strip_buf: &mut Vec<Strip>,
    alpha_buf: &mut Vec<u8>,
    canvas: Option<CanvasRect>,
) {
    if rect.is_zero_area() {
        return;
    }

    let rect_x0 = rect.x0 as f32;
    let rect_y0 = rect.y0 as f32;
    let rect_x1 = rect.x1 as f32;
    let rect_y1 = rect.y1 as f32;

    // Integer pixel bounds.
    let px_x0 = rect_x0.floor() as u16;
    let px_y0 = rect_y0.floor() as u16;
    let px_y1 = rect_y1.ceil() as u16;

    let left_tile_x = (px_x0 / Tile::WIDTH) * Tile::WIDTH;
    // Inclusive, so don't use `ceil` here but just `rect_x1` directly.
    let right_tile_x = (rect_x1 as u16 / Tile::WIDTH) * Tile::WIDTH;

    let y0 = u32::from((px_y0 / Tile::HEIGHT) * Tile::HEIGHT);
    let y1 = (u32::from(px_y1) + u32::from(Tile::HEIGHT - 1)) / u32::from(Tile::HEIGHT)
        * u32::from(Tile::HEIGHT);
    // Include one tile past the right edge so the right-edge tile column is
    // covered by the edge-row wide-strip loop.
    let x_end = u32::from(right_tile_x) + u32::from(Tile::WIDTH);

    if x_end <= u32::from(left_tile_x) || y1 <= y0 {
        return;
    }

    let tile_start_y = y0 / u32::from(Tile::HEIGHT);
    let tile_end_y = y1 / u32::from(Tile::HEIGHT);

    // A right strip is only needed when the rect spans more than one tile column.
    let needs_right_strip = right_tile_x > left_tile_x;

    let left_x_cov = coverage(left_tile_x, rect_x0, rect_x1);
    let right_x_cov = coverage(right_tile_x, rect_x0, rect_x1);
    let single_column = rect_x0.floor() + 1. == rect_x1.ceil();
    let single_row = rect_y0.floor() + 1. == rect_y1.ceil();
    let mask = |x: &[f32; 4]| {
        if let Some(mode) = canvas {
            canvas_tile(mode, s, *x, [1.; 4], single_column, false)
        } else {
            alpha_mask_from_x_coverage(s, x)
        }
    };
    let left_x_mask = mask(&left_x_cov);
    let right_x_mask = mask(&right_x_cov);

    for tile_y in tile_start_y..tile_end_y {
        let strip_y = tile_y * u32::from(Tile::HEIGHT);
        let strip_y = strip_y as u16;
        let strip_y_f = strip_y as f32;
        let strip_y_end_f = strip_y as f32 + Tile::HEIGHT as f32;

        // A row is an "edge" if the rect's top or bottom boundary falls
        // *inside* it (i.e. partial vertical coverage).
        let is_top_edge = strip_y_f < rect_y0 && rect_y0 < strip_y_end_f;
        let is_bottom_edge = strip_y_f < rect_y1 && rect_y1 < strip_y_end_f;

        if is_top_edge || is_bottom_edge {
            let alpha_start = alpha_buf.len() as u32;

            let y_cov = coverage(strip_y, rect_y0, rect_y1);
            let mut col = u32::from(left_tile_x);
            while col + u32::from(Tile::WIDTH) <= x_end {
                // TODO: We could optimize this so this is only computed for the left-most and right-most
                // tile of the edge, all intermediate tiles have full horizontal coverage.
                let x_cov = coverage(col as u16, rect_x0, rect_x1);
                let combined = if let Some(mode) = canvas {
                    canvas_tile(mode, s, x_cov, y_cov, single_column, single_row)
                } else {
                    combined_tile_alpha(s, &x_cov, &y_cov)
                };
                alpha_buf.extend_from_slice(combined.as_slice());
                col += u32::from(Tile::WIDTH);
            }

            strip_buf.push(Strip::new(left_tile_x, strip_y, alpha_start, false));
        } else {
            let alpha_start = alpha_buf.len() as u32;
            alpha_buf.extend_from_slice(left_x_mask.as_slice());
            strip_buf.push(Strip::new(left_tile_x, strip_y, alpha_start, false));

            if needs_right_strip {
                // `fill_gap = true` tells the renderer to fill solid 0xFF
                // between the previous strip's end and this strip's start.
                let alpha_start = alpha_buf.len() as u32;
                alpha_buf.extend_from_slice(right_x_mask.as_slice());
                strip_buf.push(Strip::new(right_tile_x, strip_y, alpha_start, true));
            }
        }
    }

    // Sentinel strip: marks the end of the strip list for this shape.
    let last_strip_y = ((tile_end_y - 1) * u32::from(Tile::HEIGHT)) as u16;
    strip_buf.push(Strip::sentinel(last_strip_y, alpha_buf.len() as u32));
}

/// Compute fractional pixel coverage for `N` consecutive pixels starting at `start`.
#[inline(always)]
fn coverage<const N: usize>(start: u16, rect_lo: f32, rect_hi: f32) -> [f32; N] {
    let mut cov = [0.0_f32; N];

    #[allow(clippy::needless_range_loop, reason = "better clarity")]
    for i in 0..N {
        let px = (start as usize + i) as f32;
        cov[i] = (rect_hi.min(px + 1.0) - rect_lo.max(px)).clamp(0.0, 1.0);
    }
    cov
}

/// Build an alpha mask for the 4x4 tile from the given horizontal coverages,
/// splatting them across the other dimension.
#[inline(always)]
fn alpha_mask_from_x_coverage<S: Simd>(s: S, cov: &[f32; Tile::WIDTH as usize]) -> u8x16<S> {
    let mut buf = [0_u8; 16];

    #[allow(clippy::needless_range_loop, reason = "better clarity")]
    for col in 0..Tile::WIDTH as usize {
        let alpha = (cov[col] * 255.0 + 0.5) as u8;
        let base = col * Tile::HEIGHT as usize;
        buf[base..base + Tile::HEIGHT as usize].fill(alpha);
    }

    u8x16::from_slice(s, &buf)
}

/// Compute the alphas for a single 4x4 tile, taking horizontal as well as vertical coverage
/// of the rectangle into account.
#[inline(always)]
fn combined_tile_alpha<S: Simd>(
    s: S,
    x_cov: &[f32; Tile::WIDTH as usize],
    y_cov: &[f32; Tile::HEIGHT as usize],
) -> u8x16<S> {
    let mut buf = [0_u8; 16];
    for (col, xc) in x_cov.iter().copied().enumerate() {
        for (row, yc) in y_cov.iter().copied().enumerate() {
            buf[col * Tile::HEIGHT as usize + row] = (xc * yc * 255.0 + 0.5) as u8;
        }
    }

    u8x16::from_slice(s, &buf)
}

// A one-row span uses an inclusive final subpixel. A single column
// against a full row similarly scales by 255. Other corner products
// truncate on the 256-unit grid before saturation.
fn canvas_tile<S: Simd>(
    mode: CanvasRect,
    s: S,
    x: [f32; 4],
    y: [f32; 4],
    single_column: bool,
    single_row: bool,
) -> u8x16<S> {
    let mut buf = [0; 16];
    for (col, width) in x.iter().enumerate() {
        for (row, height) in y.iter().enumerate() {
            if mode == CanvasRect::WidePath {
                // The analytic rectangle scanner truncates pixel area and
                // collapses coverage within 1/32 of either endpoint.
                buf[4 * col + row] = match (width * height * 255.) as u8 {
                    0..=7 => 0,
                    248.. => 255,
                    alpha => alpha,
                };
                continue;
            }
            let w = (width * 256.) as u32;
            let mut h = (height * 256.) as u32;
            if single_row || (single_column && h == 256) {
                h = h.saturating_sub(1);
            }
            buf[4 * col + row] = (((w * h) >> 8).min(255)) as u8;
        }
    }
    u8x16::from_slice(s, &buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn wide_path_edges() {
        assert!(!wide_canvas_path(Rect::new(0., 0., 2., 3.)));
        assert!(!wide_canvas_path(Rect::new(0., 0., 2.000_000_01, 3.)));
        assert!(wide_canvas_path(Rect::new(0., 0., 2.01, 3.)));
        let mut alpha = Vec::new();
        render_canvas(
            CanvasRect::WidePath,
            Level::baseline(),
            Rect::new(0.5, 0.0625, 3.5, 2.0625),
            &mut Vec::new(),
            &mut alpha,
        );
        assert_eq!(&alpha[..8], &[119, 127, 0, 0, 239, 255, 15, 0]);
    }

    #[test]
    fn canvas_rect_edges() {
        for (rect, expected) in [
            (Rect::new(0., 0.1, 2., 0.3), [50, 0, 50, 0]),
            (Rect::new(0.5, 0., 2., 1.), [127, 0, 255, 0]),
            (Rect::new(0.25, 0.25, 1.05, 1.05), [144, 9, 9, 0]),
        ] {
            let mut alpha = Vec::new();
            render_canvas(
                CanvasRect::Immediate,
                Level::baseline(),
                rect,
                &mut Vec::new(),
                &mut alpha,
            );
            assert_eq!([alpha[0], alpha[1], alpha[4], alpha[5]], expected);
        }
    }

    #[test]
    fn render_edge_row_at_u16_right_edge() {
        let mut strips = Vec::new();
        let mut alphas = Vec::new();
        let rect = Rect::new(f64::from(u16::MAX - 3), 0.5, f64::from(u16::MAX), 3.5);

        render(Level::baseline(), rect, &mut strips, &mut alphas);

        assert_eq!(strips.len(), 2);
        assert_eq!(strips[0].x, u16::MAX - 3);
        assert_eq!(strips[0].alpha_idx(), 0);
        assert_eq!(
            alphas.len(),
            usize::from(Tile::WIDTH) * usize::from(Tile::HEIGHT)
        );
        assert!(strips[1].is_sentinel());
    }

    #[test]
    fn render_edge_row_at_u16_bottom_edge() {
        let mut strips = Vec::new();
        let mut alphas = Vec::new();
        let rect = Rect::new(0.5, f64::from(u16::MAX - 3), 3.5, f64::from(u16::MAX));

        render(Level::baseline(), rect, &mut strips, &mut alphas);

        assert_eq!(strips.len(), 2);
        assert_eq!(strips[0].y, u16::MAX - 3);
        assert_eq!(strips[0].alpha_idx(), 0);
        assert_eq!(
            alphas.len(),
            usize::from(Tile::WIDTH) * usize::from(Tile::HEIGHT)
        );
        assert!(strips[1].is_sentinel());
    }
}
