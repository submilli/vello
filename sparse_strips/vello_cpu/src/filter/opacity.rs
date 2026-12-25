// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! CSS opacity is an alpha component transfer (Filter Effects §13.1).
use super::channels::{premultiplied8, quantize, straight};
use alloc::vec::Vec;
use vello_common::filter::graph::{ColorSpace, Input, Node, SvgGraph};
use vello_common::pixmap::Pixmap;

pub(super) fn slope(node: &Node) -> Option<f32> {
    if node.color_space != ColorSpace::Srgb {
        return None;
    }
    node.primitive.opacity_amount()
}

/// A URL in a CSS filter list sends the entire chain through the SVG graph.
/// Walk back through matching crops only. Admission bounds predecessor
/// links to 32 nodes and keeps their inputs for all other consumers.
pub(super) fn graph_run(graph: &SvgGraph, node: &Node) -> (Input, Vec<f32>) {
    let mut current = node;
    let mut amounts = Vec::new();
    while let Some(amount) = slope(current) {
        amounts.push(amount);
        let Input::Result(index) = current.input else {
            break;
        };
        let previous = &graph.nodes()[index];
        if previous.region != node.region || slope(previous).is_none() {
            break;
        }
        current = previous;
    }
    (current.input, amounts)
}

/// Group only consecutive opacity operations. Blurs and other filters
/// consume a stored pixel and must break the run.
pub(super) fn execute<T>(
    pixels: &mut Pixmap,
    steps: &[T],
    amount: impl Fn(&T) -> Option<f32>,
    mut other: impl FnMut(&mut Pixmap, &T),
) {
    for group in steps.chunk_by(|a, b| amount(a).is_some() && amount(b).is_some()) {
        match group {
            [step] if amount(step).is_none() => other(pixels, step),
            _ => apply(pixels, group.iter().filter_map(&amount)),
        }
    }
}

/// Chrome truncates the alpha byte at each transfer but keeps straight RGB
/// until the end of the run. Compose the transfers once per layer.
pub(super) fn apply(pixels: &mut Pixmap, amounts: impl IntoIterator<Item = f32>) {
    let mut table: [u8; 256] = core::array::from_fn(|i| i as u8);
    for amount in amounts {
        for byte in &mut table {
            *byte = (f32::from(*byte) * amount) as u8;
        }
    }
    for pixel in pixels.data_mut() {
        let mut channels = straight(*pixel, ColorSpace::Srgb);
        // The transfer table indexes straight 8-bit channels, even for
        // identity RGB. Quantize before applying the new alpha.
        for value in &mut channels[..3] {
            *value = f32::from(quantize(*value)) / 255.0;
        }
        channels[3] = f32::from(table[usize::from(pixel.a)]) / 255.0;
        *pixel = premultiplied8(channels);
    }
    pixels.recompute_may_have_transparency();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::{context::ScratchBuffer, filter_highp};
    use vello_common::color::PremulRgba8;
    use vello_common::filter_effects::{Filter, FilterFunction};
    use vello_common::kurbo::Affine;

    #[test]
    fn invalid_opacity_is_rejected_in_chains_and_inert_alone() {
        let filter = Filter::from_function(FilterFunction::Opacity { amount: f32::NAN });
        assert!(Filter::from_chain(filter.graph.primitives.iter().cloned()).is_none());
        for render in [crate::filter::filter_lowp, filter_highp] {
            let mut pixels = Pixmap::new(1, 1);
            pixels.data_mut()[0].a = 255;
            render(
                &filter,
                &mut pixels,
                &mut ScratchBuffer::default(),
                Affine::IDENTITY,
            );
            assert_eq!(pixels.data()[0].a, 255);
        }
    }

    #[test]
    fn graph_opacity_stops_at_a_different_crop() {
        use vello_common::kurbo::{Point, Rect};
        let region = Rect::new(0.0, 0.0, 2.0, 1.0);
        let transfer = |input, region| Node {
            primitive: Filter::from_function(FilterFunction::Opacity { amount: 0.5 })
                .graph
                .primitives[0]
                .clone(),
            input,
            input2: None,
            region,
            color_space: ColorSpace::Srgb,
        };
        let graph = SvgGraph::new(
            [
                transfer(Input::SourceGraphic, Rect::new(0.0, 0.0, 1.0, 1.0)),
                transfer(Input::Result(0), region),
                transfer(Input::Result(1), region),
            ],
            region,
            2,
        )
        .unwrap();
        let mut pixels = Pixmap::new(2, 1);
        pixels.data_mut().fill(PremulRgba8 {
            r: 195,
            g: 103,
            b: 51,
            a: 255,
        });
        crate::filter::graph::apply_svg_graph(&graph, &mut pixels, Point::ZERO).unwrap();
        let p = pixels.data()[0];
        assert_eq!((p.r, p.g, p.b, p.a), (24, 12, 6, 31));
        assert_eq!(pixels.data()[1].a, 0);
    }

    #[test]
    fn translucent_input_uses_straight_byte_channels() {
        let mut pixels = Pixmap::new(1, 1);
        pixels.data_mut()[0] = PremulRgba8 {
            r: 99,
            g: 52,
            b: 26,
            a: 129,
        };
        apply(&mut pixels, [0.75, 0.75]);
        let p = pixels.data()[0];
        assert_eq!((p.r, p.g, p.b, p.a), (55, 29, 14, 72));
    }

    #[test]
    fn consecutive_transfers_keep_straight_color_until_storage() {
        let mut pixels = Pixmap::new(1, 1);
        pixels.data_mut()[0] = PremulRgba8 {
            r: 195,
            g: 103,
            b: 51,
            a: 255,
        };
        let filter = Filter::from_chain([0.5, 0.5].map(|amount| {
            Filter::from_function(FilterFunction::Opacity { amount })
                .graph
                .primitives[0]
                .clone()
        }))
        .unwrap();
        filter_highp(
            &filter,
            &mut pixels,
            &mut ScratchBuffer::default(),
            Affine::IDENTITY,
        );
        let p = pixels.data()[0];
        assert_eq!((p.r, p.g, p.b, p.a), (48, 25, 13, 63));
        assert!(pixels.may_have_transparency());
    }
}
