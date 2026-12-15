"""Checks of standalone Glass on both sides of the interface."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def _hit(side):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0., 0., side)
    return si


def _glass(**kwargs):
    params = {'type': 'blender_glass', 'ior': 1.5, 'color': {'type': 'rgb', 'value': [.1, .5, .8]}}
    return mi.load_dict({**params, **kwargs})


@pytest.mark.parametrize('side', [1., -1.])
def test_polished_selection_and_mask(variant_cuda_ad_rgb, side):
    ctx, shader, si = mi.BSDFContext(), _glass(), _hit(side)
    for sample, probability, is_reflected in [(.03, .04, True), (.2, .96, False)]:
        bs, value = shader.sample(ctx, si, sample, [.25, .4])
        assert dr.all(bs.is_delta() & ~bs.is_null())
        dr.assert_allclose(bs.pdf, probability)
        dr.assert_allclose(bs.wo, si.wi if is_reflected else -si.wi)
        dr.assert_allclose(bs.eta, 1. if is_reflected else 1.5 ** side)
        dr.assert_allclose(value, [.1, .5, .8])
        dr.assert_allclose(shader.pdf(ctx, si, bs.wo), 0.)
    ctx.type_mask = +mi.BSDFFlags.DeltaTransmission
    bs, value = shader.sample(ctx, si, .01, [.15, .5])
    dr.assert_allclose(bs.pdf, 1.)
    dr.assert_allclose(bs.wo, -si.wi)
    dr.assert_allclose(value, [.096, .48, .768])


@pytest.mark.parametrize('side', [1., -1.])
@pytest.mark.parametrize('distribution', ['ggx', 'beckmann', 'multi_ggx'])
def test_rough_glass(variant_cuda_ad_rgb, side, distribution):
    shader = _glass(distribution=distribution, roughness=.4,
                    anisotropy=.4, rotation=.2)
    ctx, si = mi.BSDFContext(), _hit(side)
    eta = 1.5 ** side
    # At normal incidence the product of the two signed axes is r^4.
    D = 1 / (math.pi * .4 ** 4)
    for direction, expected in [(si.wi, D * .04 / 4),
                                (-si.wi, D * .96 * (eta / (eta - 1)) ** 2)]:
        value, pdf = shader.eval_pdf(ctx, si, direction)
        dr.assert_allclose(pdf, expected, rtol=3e-5)
        if distribution != 'multi_ggx':
            dr.assert_allclose(value / pdf, [.1, .5, .8])
    for u in (.001, .8):
        bs, value = shader.sample(ctx, si, u, [.42, .6])
        assert dr.all((bs.pdf > 0.) & ~bs.is_delta())
        dr.assert_allclose(bs.sampled_roughness_squared, .4 ** 4)
        v, pdf = shader.eval_pdf(ctx, si, bs.wo)
        dr.assert_allclose(pdf, bs.pdf, rtol=1e-4)
        dr.assert_allclose(v, value * bs.pdf, rtol=1e-4)


def test_total_internal_reflection(variant_cuda_ad_rgb):
    ctx, shader, si = mi.BSDFContext(), _glass(), _hit(-1.)
    si.wi = mi.Vector3f(.8, 0., -.6)
    bs, value = shader.sample(ctx, si, .95, [.8, .6])
    dr.assert_allclose(bs.pdf, 1.)
    dr.assert_allclose(bs.wo, mi.reflect(si.wi))
    dr.assert_allclose(value, [.1, .5, .8])
    ctx.type_mask = +mi.BSDFFlags.DeltaTransmission
    bs, value = shader.sample(ctx, si, .4, [.1, .6])
    dr.assert_allclose(bs.pdf, 0.)
    dr.assert_allclose(value, 0.)


def test_matched_interface_spends_a_transmission_bounce(variant_cuda_ad_rgb):
    ctx, shader, si = mi.BSDFContext(), _glass(ior=1., roughness=.7), _hit(1.)
    bs, value = shader.sample(ctx, si, .4, [.55, .64])
    assert dr.all(bs.is_delta() & ~bs.is_null())
    dr.assert_allclose(bs.wo, -si.wi, atol=1e-6)
    dr.assert_allclose(bs.pdf, 1.)
    dr.assert_allclose(value, [.1, .5, .8])


@pytest.mark.parametrize('side', [1., -1.])
def test_glass_compensation(variant_cuda_ad_rgb, side):
    shader = _glass(ior=1.45, color=1., roughness=1., distribution='multi_ggx')
    ctx, si = mi.BSDFContext(), _hit(side)
    rng = mi.PCG32(size=131072, initstate=mi.UInt64(43))
    u = mi.Point2f(rng.next_float32(), rng.next_float32())
    bs, weight = shader.sample(ctx, si, rng.next_float32(), u)
    assert dr.all(dr.isfinite(weight), axis=None)
    assert dr.all((bs.pdf == 0.) | ((bs.wo.z * side > 0.)
                  == mi.has_flag(bs.sampled_type, mi.BSDFFlags.GlossyReflection)))
    dr.assert_allclose(dr.mean(weight[0]), 1., atol=.015)


@pytest.mark.parametrize("node", ["blender_glossy", "blender_glass"])
@pytest.mark.parametrize("distribution", ["ggx", "beckmann", "multi_ggx"])
@pytest.mark.parametrize("roughness", [0., .4])
def test_unpolarized_spectral_tint(variant_cuda_ad_spectral, node, distribution, roughness):
    """Use a non-RGB response at all four sampled wavelengths."""
    si, ctx = _hit(1.), mi.BSDFContext()
    si.wavelengths = mi.Spectrum(400., 500., 600., 700.)
    bsdf = mi.load_dict({
        "type": node, "distribution": distribution, "roughness": roughness,
        "color": {"type": "regular", "wavelength_min": 400., "wavelength_max": 700.,
                  "values": ".3,.7,.2,.9"},
    })
    sample, value = bsdf.sample(ctx, si, .02, [.31, .27])
    assert dr.all(sample.pdf > 0)
    assert dr.all(dr.isfinite(value), axis=None)
    if roughness == 0.:
        assert dr.all(sample.is_delta())
        dr.assert_allclose(value, [.3, .7, .2, .9], atol=1.e-5)
    else:
        ev, pdf = bsdf.eval_pdf(ctx, si, sample.wo)
        dr.assert_allclose(ev, value * sample.pdf, rtol=5.e-5)
        dr.assert_allclose(pdf, sample.pdf, rtol=5.e-5)
