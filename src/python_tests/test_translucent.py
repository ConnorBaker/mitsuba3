"""Diffuse transmission, active masks and component selection."""

import drjit as dr
import mitsuba as mi
import pytest


@pytest.mark.parametrize("side", [1., -1.])
def test_translucent_lane_masks(variant_cuda_ad_rgb, side):
    b = mi.load_dict({'type': 'translucent', 'color': 0.75})
    si = dr.zeros(mi.SurfaceInteraction3f, 2)
    si.wi = mi.Vector3f(0, 0, side)
    ctx = mi.BSDFContext()
    active = mi.Bool([True, False])
    sample, weight = b.sample(ctx, si, .4, [.2, .6], active)
    assert dr.all(sample.wo.z * side < 0)
    assert dr.all(sample.sampled_component == 0)
    assert dr.all(mi.has_flag(sample.sampled_type, mi.BSDFFlags.DiffuseTransmission))
    assert dr.allclose(weight, mi.UnpolarizedSpectrum(mi.Float([.75, 0])))
    assert sample.pdf[0] > 0 and sample.pdf[1] == 0.0
    value, pdf = b.eval_pdf(ctx, si, sample.wo, active)
    assert dr.allclose(pdf, sample.pdf)
    assert dr.allclose(weight * sample.pdf, value)
    assert dr.allclose(b.pdf(ctx, si, -sample.wo, True), 0)
    ctx.component = 1
    assert dr.allclose(b.pdf(ctx, si, sample.wo, True), 0)
    assert dr.allclose(b.eval(ctx, si, sample.wo, True), 0)
    ctx = mi.BSDFContext()
    ctx.type_mask = +mi.BSDFFlags.DiffuseReflection
    assert dr.allclose(b.pdf(ctx, si, sample.wo, True), 0)
