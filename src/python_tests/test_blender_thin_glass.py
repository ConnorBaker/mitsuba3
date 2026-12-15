"""Cycles 5.3 thin-wall checks using independent scalar interface equations."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def _hit(side=1., event='Camera', mu=1.):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wi = mi.Vector3f(math.sqrt(1. - mu * mu), 0., side * mu)
    si.sh_frame = mi.Frame3f(mi.Normal3f(0., 0., 1.))
    si.n = mi.Normal3f(0., 0., 1.)
    si.ray_mask = mi.UInt32(int(getattr(mi.RayMask, event)))
    return si


def _thin(**kwargs):
    return mi.load_dict({'type': 'blender_thin_glass', 'roughness': 0., 'ior': 1.5,
                         **kwargs})


@pytest.mark.parametrize('mu', [.15, .5, .8, 1.])
def test_tinted_oblique_slab(variant_cuda_ad_rgb, mu):
    from mitsuba.python.ad.bsdfs.blender_thin_glass import slab_fresnel
    base = [.21, .5, .78]
    tint = [.3, .81, .99]
    r, t = slab_fresnel(mi.Float(mu), mi.Float(1.5), mi.Color3f(base), mi.Color3f(tint))
    ct = math.sqrt(1. - (1. - mu * mu) / 2.25)
    fresnel = .5 * (((mu - 1.5 * ct) / (mu + 1.5 * ct)) ** 2 +
                    ((1.5 * mu - ct) / (1.5 * mu + ct)) ** 2)
    s = (fresnel - .04) / .96
    for channel, (c, scale) in enumerate(zip(base, tint)):
        f = (1. - s) * .04 * scale + s
        absorb = c ** (1. / ct)
        # Directly sum 100 internal round trips.
        transmission = sum(absorb * (1. - f) ** 2 * (absorb * f) ** (2 * k)
                           for k in range(100))
        reflection = f + transmission * absorb * f
        dr.assert_allclose(t[channel], transmission, atol=2e-6)
        dr.assert_allclose(r[channel], reflection, atol=2e-6)


@pytest.mark.parametrize('side', [-1., 1.])
def test_two_interfaces_and_shadow_weight(variant_cuda_ad_rgb, side):
    bsdf, ctx, si = _thin(), mi.BSDFContext(), _hit(side)
    for event, expected, sample in [('DeltaReflection', 1 / 13, .04),
                                    ('DeltaTransmission', 12 / 13, .4)]:
        bs, weight = bsdf.sample(ctx, si, sample, [.25, .85])
        assert dr.all(mi.has_flag(bs.sampled_type, getattr(mi.BSDFFlags, event)))
        dr.assert_allclose(bs.pdf, expected)
        dr.assert_allclose(bs.wo, si.wi if event == 'DeltaReflection' else -si.wi)
        dr.assert_allclose(bs.eta, 1.)
        dr.assert_allclose(weight, 1.)
    dr.assert_allclose(bsdf.eval_null(_hit(side, 'Shadow')), 12 / 13)
    bs, weight = bsdf.sample(ctx, _hit(side, 'Glossy'), .9, [.15, .3])
    assert dr.all(bs.is_null())
    dr.assert_allclose(weight, 1.)
    ctx.type_mask = +mi.BSDFFlags.DeltaTransmission
    bs, weight = bsdf.sample(ctx, si, .04, [.4, .45])
    dr.assert_allclose(bs.pdf, 1.)
    dr.assert_allclose(weight, 12 / 13)


@pytest.mark.parametrize('side', [-1., 1.])
def test_rough_lobes(variant_cuda_ad_rgb, side):
    ctx, si = mi.BSDFContext(), _hit(side, mu=.85)
    bsdf = _thin(roughness=.6)
    dr.assert_allclose(bsdf.eval_null(_hit(side, 'Shadow')), 0.)
    for u, expected in ((.01, .36), (.7, .36 * 3.4 * .5 / 1.5 ** 3)):
        bs, w = bsdf.sample(ctx, si, u, [.48, .51])
        assert dr.all((bs.pdf > 0.) & ~bs.is_delta() & ~bs.is_null())
        assert dr.all((bs.wo.z * side > 0.) == (u < .5))
        dr.assert_allclose(bs.sampled_roughness_squared, expected ** 2, rtol=1e-5)
        dr.assert_allclose(bs.eta, 1.)
        value, pdf = bsdf.eval_pdf(ctx, si, bs.wo)
        dr.assert_allclose(pdf, bs.pdf, rtol=1e-4)
        dr.assert_allclose(w * bs.pdf, value, rtol=1e-4)


def test_colored_null_preserves_absorption(variant_cuda_ad_rgb):
    bsdf = _thin(ior=1., color={'type': 'rgb', 'value': [.2, .4, .8]})
    si = _hit(event='Shadow', mu=.5)
    dr.assert_allclose(bsdf.eval_null(si), [.04, .16, .64], atol=2e-6)
    si = _hit(event='Camera', mu=.5)
    bs, weight = bsdf.sample(mi.BSDFContext(), si, .0, [.1, .7])
    assert dr.all(~bs.is_null() & bs.is_delta())
    dr.assert_allclose(bs.wo, -si.wi)
    dr.assert_allclose(weight, [.04, .16, .64], atol=2e-6)


@pytest.mark.parametrize('roughness', [0., .45])
def test_spectral_slab_transmission(variant_cuda_ad_spectral, roughness):
    si, ctx = _hit(), mi.BSDFContext()
    si.wavelengths = mi.Spectrum(400., 500., 600., 700.)
    sheet = _thin(roughness=roughness,
                  color={'type': 'regular', 'wavelength_min': 400., 'wavelength_max': 700.,
                         'values': '.2,.6,.4,.8'},
                  spec_tint={'type': 'regular', 'wavelength_min': 400., 'wavelength_max': 700.,
                             'values': '.85,.3,.64,.2'})
    sample, weight = sheet.sample(ctx, si, .99, [.35, .52])
    assert dr.all((sample.pdf > 0.) & (sample.wo.z < 0.))
    if roughness == 0.:
        assert dr.all(sample.is_delta())
        for channel, (a, t) in enumerate(zip([.2, .6, .4, .8], [.85, .3, .64, .2])):
            f = .04 * t
            transmission = a * (1. - f) ** 2 / (1. - (a * f) ** 2)
            dr.assert_allclose(weight[channel] * sample.pdf, transmission, atol=2.e-5)
    else:
        val, pdf = sheet.eval_pdf(ctx, si, sample.wo)
        dr.assert_allclose(val, weight * sample.pdf, rtol=1.e-4)
        dr.assert_allclose(pdf, sample.pdf, rtol=1.e-4)
