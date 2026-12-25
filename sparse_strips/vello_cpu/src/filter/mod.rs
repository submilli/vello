// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Filter effects implementation for `vello_cpu`.
//!
//! This module provides CPU-based implementations of SVG filter effects,
//! supporting both low-precision (u8) and high-precision (f32) rendering paths.
//! Filters are applied to rendered layer pixmaps and may use scratch storage for
//! intermediate buffers.

mod bounds;
mod chain;
mod channels;
mod color_matrix;
pub(crate) mod context;
mod convolve;
mod displacement;
mod drop_shadow;
mod flood;
mod gaussian_blur;
pub(crate) mod graph;
mod image;
mod lighting;
mod morphology;
mod offset;
mod opacity;
#[cfg(test)]
mod reach_tests;
mod shift;
mod svg_blend;
mod svg_blur;
mod svg_channels;
mod svg_composite;
mod svg_frame;
mod svg_gaussian;
mod svg_node;
mod svg_rescale;
mod turbulence;

use context::ScratchBuffer;
use vello_common::filter::PreparedFilter;
use vello_common::filter_effects::{Filter, FilterPrimitive};
use vello_common::kurbo::Affine;
use vello_common::pixmap::Pixmap;

/// Apply a filter layer's filter to its rendered `pixmap`: a planned chain of
/// blurs over its layers ([`chain`]), otherwise the kernel's own path.
pub(crate) fn apply_layer<S: vello_common::fearless_simd::Simd, F: crate::fine::FineKernel<S>>(
    filter: &Filter,
    pixmap: &mut Pixmap,
    scratch: &mut ScratchBuffer,
    transform: Affine,
    placement: vello_common::filter::FilterLayerPlacement,
) {
    if !chain::try_apply(filter, pixmap, transform, placement) {
        F::filter_layer(pixmap, filter, scratch, transform);
    }
}

/// Trait for filter effects that can be applied to layers.
///
/// Each filter implements this trait with both u8 and f32 variants
/// to support different rendering backends and precision requirements.
/// The low-precision path (`execute_lowp`) uses 8-bit color channels for
/// better performance, while the high-precision path (`execute_highp`)
/// uses 32-bit floating-point for higher quality at the cost of speed.
pub(crate) trait FilterEffect {
    /// Apply the low-precision (u8) version of the filter.
    ///
    /// # Arguments
    /// * `pixmap` - The target pixmap containing rendering metadata
    /// * `filter_scratch` - Reusable scratch storage for intermediate buffers
    fn execute_lowp(&self, pixmap: &mut Pixmap, filter_scratch: &mut ScratchBuffer);

    /// Apply the high-precision (f32) version of the filter.
    ///
    /// # Arguments
    /// * `pixmap` - The target pixmap containing rendering metadata
    /// * `filter_scratch` - Reusable scratch storage for intermediate buffers
    fn execute_highp(&self, pixmap: &mut Pixmap, filter_scratch: &mut ScratchBuffer);
}

fn apply_color_or_chain(
    filter: &Filter,
    pixmap: &mut Pixmap,
    mut run: impl FnMut(&mut Pixmap, &Filter),
) -> bool {
    let primitives = filter.graph.primitives.as_slice();
    if filter.graph.is_sequential() {
        opacity::execute(
            pixmap,
            primitives,
            FilterPrimitive::opacity_amount,
            |pixels, primitive| {
                run(pixels, &Filter::from_primitive(primitive.clone()));
            },
        );
        return true;
    }
    match primitives {
        [FilterPrimitive::ColorMatrix { matrix }] => color_matrix::apply(pixmap, matrix),
        [primitive @ FilterPrimitive::ComponentTransfer { .. }] => {
            // Direct construction bypasses chain admission. Ignore invalid
            // opacity (including NaN) and unsupported standalone transfers.
            if let Some(amount) = primitive.opacity_amount() {
                opacity::apply(pixmap, [amount]);
            }
        }
        _ => return false,
    }
    true
}

/// Apply the low-precision (u8) version of a filter effect to a layer.
///
/// This function dispatches filter primitives from a filter graph to their
/// corresponding CPU implementations using 8-bit color channels.
///
/// # Arguments
/// * `filter` - The filter containing the graph of primitives to apply
/// * `pixmap` - The target pixmap containing rendering metadata
/// * `filter_scratch` - Reusable scratch storage for intermediate buffers
/// * `transform` - The transformation matrix to extract scale from for filter parameters
///
/// # Limitations
/// Supports single primitives and the explicit sequential CPU chain constructor.
/// General SVG graph connections remain unsupported.
pub(crate) fn filter_lowp(
    filter: &Filter,
    pixmap: &mut Pixmap,
    filter_scratch: &mut ScratchBuffer,
    transform: Affine,
) {
    if apply_color_or_chain(filter, pixmap, |pixels, step| {
        filter_lowp(step, pixels, filter_scratch, transform);
    }) {
        return;
    }
    let prepared_filter = PreparedFilter::new(filter, &transform);

    match prepared_filter {
        PreparedFilter::Flood(flood) => {
            flood.execute_lowp(pixmap, filter_scratch);
        }
        PreparedFilter::GaussianBlur(blur) => {
            blur.execute_lowp(pixmap, filter_scratch);
        }
        PreparedFilter::Offset(offset) => {
            offset.execute_lowp(pixmap, filter_scratch);
        }
        PreparedFilter::DropShadow(drop_shadow) => {
            drop_shadow.execute_lowp(pixmap, filter_scratch);
        }
    }
}

/// Apply the high-precision (f32) version of a filter effect to a layer.
///
/// This function dispatches filter primitives from a filter graph to their
/// corresponding CPU implementations using 32-bit floating-point color channels.
///
/// # Arguments
/// * `filter` - The filter containing the graph of primitives to apply
/// * `pixmap` - The target pixmap containing rendering metadata
/// * `filter_scratch` - Reusable scratch storage for intermediate buffers
/// * `transform` - The transformation matrix to extract scale from for filter parameters
///
/// # Limitations
/// Supports single primitives and the explicit sequential CPU chain constructor.
/// General SVG graph connections remain unsupported.
pub(crate) fn filter_highp(
    filter: &Filter,
    pixmap: &mut Pixmap,
    filter_scratch: &mut ScratchBuffer,
    transform: Affine,
) {
    if apply_color_or_chain(filter, pixmap, |pixels, step| {
        filter_highp(step, pixels, filter_scratch, transform);
    }) {
        return;
    }
    let prepared_filter = PreparedFilter::new(filter, &transform);

    match prepared_filter {
        PreparedFilter::Flood(flood) => {
            flood.execute_highp(pixmap, filter_scratch);
        }
        PreparedFilter::GaussianBlur(blur) => {
            blur.execute_highp(pixmap, filter_scratch);
        }
        PreparedFilter::Offset(offset) => {
            offset.execute_highp(pixmap, filter_scratch);
        }
        PreparedFilter::DropShadow(drop_shadow) => {
            drop_shadow.execute_highp(pixmap, filter_scratch);
        }
    }
}
