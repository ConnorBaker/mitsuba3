"""Transmission-only GGX and Beckmann interfaces on both incidence sides."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def _point(wi):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wi = mi.Vector3f(wi)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    return si


def _shader(distribution='ggx', roughness=0., ior=1.5, kind='blender_refraction'):
    return mi.load_dict({
        'type': kind, 'distribution': distribution, 'roughness': roughness,
        'ior': ior, 'color': {'type': 'rgb', 'value': [.25, .5, .75]},
    })


@pytest.mark.parametrize('side', [1., -1.])
def test_smooth_snell_no_fresnel(variant_cuda_ad_rgb, side):
    ctx, shader = mi.BSDFContext(), _shader()
    si = _point([.4, 0., side * math.sqrt(.84)])
    eta = 1.5 if side > 0 else 1 / 1.5
    sample, throughput = shader.sample(ctx, si, .03, [.35, .65])
    assert dr.all(sample.is_delta() & ~sample.is_null())
    dr.assert_allclose(sample.pdf, 1.)
    dr.assert_allclose(sample.eta, eta)
    dr.assert_allclose(sample.wo, [-.4 / eta, 0., -side * math.sqrt(1 - (.4 / eta) ** 2)])
    dr.assert_allclose(throughput, [.25, .5, .75])
    dr.assert_allclose(shader.pdf(ctx, si, sample.wo), 0.)
    dr.assert_allclose(shader.eval(ctx, si, sample.wo), 0.)
    assert any(k.startswith('roughness') for k in mi.traverse(shader).keys())


def test_refraction_tir_and_mask(variant_cuda_ad_rgb):
    ctx, shader = mi.BSDFContext(), _shader()
    si = _point([.8, 0., -.6])
    sample, throughput = shader.sample(ctx, si, .6, [.12, .72])
    dr.assert_allclose(sample.pdf, 0.)
    dr.assert_allclose(throughput, 0.)
    si = _point([0., 0., 1.])
    sample, throughput = shader.sample(ctx, si, .4, [.12, .72], mi.Bool([True, False]))
    dr.assert_allclose(sample.pdf, mi.Float([1., 0.]))
    dr.assert_allclose(throughput[0], mi.Float([.25, 0.]))
    ctx.type_mask = +mi.BSDFFlags.GlossyTransmission
    sample, _ = shader.sample(ctx, si, .4, [.12, .72])
    dr.assert_allclose(sample.pdf, 0.)


@pytest.mark.parametrize('distribution', ['ggx', 'beckmann'])
@pytest.mark.parametrize('side', [1., -1.])
def test_rough_transmission(variant_cuda_ad_rgb, distribution, side):
    ctx, shader = mi.BSDFContext(), _shader(distribution, .5)
    si = _point([0., 0., side])
    eta = 1.5 if side > 0 else 1 / 1.5
    # Both isotropic distributions have D(0)=1/(pi*alpha^2), G=1.
    expected_pdf = (eta / (1 - eta)) ** 2 / (math.pi * .5 ** 4)
    value, pdf = shader.eval_pdf(ctx, si, -si.wi)
    dr.assert_allclose(pdf, expected_pdf, rtol=2e-5)
    dr.assert_allclose(value / pdf, [.25, .5, .75])
    dr.assert_allclose(shader.eval(ctx, si, si.wi), 0.)
    dr.assert_allclose(shader.pdf(ctx, si, si.wi), 0.)
    sample, weight = shader.sample(ctx, si, .7, [.35, .55])
    assert dr.all(sample.pdf > 0.) and dr.all(~sample.is_delta())
    dr.assert_allclose(sample.sampled_roughness_squared, .5 ** 4)
    value, pdf = shader.eval_pdf(ctx, si, sample.wo)
    dr.assert_allclose(sample.pdf, pdf, rtol=5e-5)
    dr.assert_allclose(weight * sample.pdf, value, rtol=5e-5)
    ctx.component = 1
    dr.assert_allclose(shader.pdf(ctx, si, sample.wo), 0.)


def test_matched_index_and_filter_glossy(variant_cuda_ad_rgb):
    si, ctx = _point([.6, 0., .8]), mi.BSDFContext()
    shader = _shader(roughness=.6, ior=1.)
    sample, weight = shader.sample(ctx, si, .3, [.35, .65])
    assert dr.all(sample.is_delta() & ~sample.is_null())
    dr.assert_allclose(sample.wo, -si.wi)
    dr.assert_allclose(weight, [.25, .5, .75])
    si.min_alpha = .2
    sample, _ = _shader().sample(ctx, si, .3, [.35, .65])
    assert dr.all(~sample.is_delta())
    dr.assert_allclose(sample.sampled_roughness_squared, .04)


def test_legacy_alpha_and_radiance_scale(variant_cuda_ad_rgb):
    ctx = mi.BSDFContext()
    shader = _shader('beckmann', .25, kind='refraction')
    si = _point([0., 0., 1.])
    value, pdf = shader.eval_pdf(ctx, si, -si.wi)
    dr.assert_allclose(pdf, 9 / (math.pi * .25 ** 2))
    dr.assert_allclose(value / pdf, mi.Color3f(.25, .5, .75) / 1.5 ** 2)


@pytest.mark.parametrize('distribution', ['ggx', 'beckmann'])
@pytest.mark.parametrize('roughness', [0., .4])
def test_spectral_transmission(variant_cuda_ad_spectral, distribution, roughness):
    si, ctx = _point([0., 0., 1.]), mi.BSDFContext()
    si.wavelengths = mi.Spectrum(400., 500., 600., 700.)
    iface = mi.load_dict({
        'type': 'blender_refraction', 'distribution': distribution, 'roughness': roughness,
        'color': {'type': 'regular', 'wavelength_min': 400., 'wavelength_max': 700.,
                  'values': '.3,.7,.2,.9'},
    })
    sample, weight = iface.sample(ctx, si, .42, [.3, .4])
    assert dr.all((sample.pdf > 0.) & (sample.wo.z < 0.))
    if roughness == 0.:
        assert dr.all(sample.is_delta())
        dr.assert_allclose(weight, [.3, .7, .2, .9], atol=1.e-5)
    else:
        val, pdf = iface.eval_pdf(ctx, si, sample.wo)
        dr.assert_allclose(val, weight * sample.pdf, rtol=1.e-4)
        dr.assert_allclose(pdf, sample.pdf, rtol=1.e-4)
