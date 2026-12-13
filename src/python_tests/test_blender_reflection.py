"""Blender 5.3 Glossy and Metallic closure checks."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def _hit(mu):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(math.sqrt(1 - mu ** 2), 0., mu)
    return si


def _rgb(values):
    if max(values) > 1.:
        return {"type": "srgb", "color": values, "unbounded": True}
    return {'type': 'rgb', 'value': values}


@pytest.mark.parametrize('mu', [1., -1., 1/7, -1/7])
def test_glancing_metal(variant_cuda_ad_rgb, mu):
    f0, tint = [.12, .34, .65], [.46, .74, .83]
    bsdf = mi.load_dict({
        'type': 'blender_metallic', 'fresnel': 'f82', 'roughness': 0.,
        'base_color': _rgb(f0), 'edge_tint': _rgb(tint),
    })
    si, ctx = _hit(mu), mi.BSDFContext()
    bs, color = bsdf.sample(ctx, si, .3, [.65, .35])
    assert dr.all(bs.is_delta())
    dr.assert_allclose(bs.pdf, 1.)
    dr.assert_allclose(bs.wo, mi.reflect(si.wi))
    expected = (f0 if abs(mu) == 1. else
                [b * (a + (1 - a) * (6 / 7) ** 5) for a, b in zip(f0, tint)])
    dr.assert_allclose(color, expected, atol=2e-6)
    dr.assert_allclose(bsdf.eval(ctx, si, bs.wo), 0.)


@pytest.mark.parametrize('model', ['ggx', 'beckmann'])
def test_physical_conductor(variant_cuda_ad_rgb, model):
    eta, k = [1.5, .2, 2.3], [2.1, 3.3, 1.6]
    bsdf = mi.load_dict({
        'type': 'blender_metallic', 'fresnel': 'conductor', 'roughness': .5,
        'distribution': model, 'ior': _rgb(eta), 'extinction': _rgb(k),
    })
    # Fresnel at normal incidence, independently per wavelength.
    expected = [((a - 1) ** 2 + b ** 2) / ((a + 1) ** 2 + b ** 2) for a, b in zip(eta, k)]
    si, ctx = _hit(1.), mi.BSDFContext()
    value, pdf = bsdf.eval_pdf(ctx, si, si.wi)
    dr.assert_allclose(value / pdf, expected, atol=2e-6)
    dr.assert_allclose(pdf, 1 / (4 * math.pi * .5 ** 4))


@pytest.mark.parametrize('model', ['ggx', 'beckmann', 'multi_ggx'])
@pytest.mark.parametrize('side', [-1., 1.])
def test_rough_reflective_sampling(variant_cuda_ad_rgb, model, side):
    color = [.5, .35, .24]
    params = {'type': 'blender_glossy', 'color': _rgb(color),
              'roughness': .35, 'distribution': model,
              'anisotropy': .3, 'rotation': .15}
    shader = mi.load_dict(params)
    si, ctx = _hit(.82 * side), mi.BSDFContext()
    bs, weight = shader.sample(ctx, si, .4, [.35, .55])
    assert dr.all((bs.pdf > 0) & ~bs.is_delta() & (bs.wo.z * side > 0))
    dr.assert_allclose(bs.sampled_roughness_squared, .35 ** 4)
    value, pdf = shader.eval_pdf(ctx, si, bs.wo)
    dr.assert_allclose(weight * bs.pdf, value, rtol=5e-5)
    dr.assert_allclose(bs.pdf, pdf, rtol=5e-5)
    dr.assert_allclose(shader.pdf(ctx, si, -si.wi), 0.)
    ctx.component = 1
    dr.assert_allclose(shader.eval(ctx, si, bs.wo), 0.)


def test_axis_and_quarter_turn(variant_cuda_ad_rgb):
    ctx, si = mi.BSDFContext(), _hit(1.)
    direction = mi.Vector3f(.6, 0., .8)

    def evaluate(a, rotation):
        bsdf = mi.load_dict({'type': 'blender_glossy', 'anisotropy': a, 'rotation': rotation,
                             'distribution': 'ggx', 'color': 1., 'roughness': .5})
        return bsdf.eval(ctx, si, direction)

    narrow = evaluate(.5, 0.)
    wide = evaluate(-.5, 0.)
    assert dr.all(narrow < wide, axis=None)
    dr.assert_allclose(evaluate(.5, .25), wide, rtol=1e-5)


def test_glossy_compensation_precedes_filter(variant_cuda_ad_rgb):
    ctx, si = mi.BSDFContext(), _hit(1.)
    si.min_alpha = mi.Float(1.)
    shader = mi.load_dict({'type': 'blender_glossy', 'distribution': 'multi_ggx',
                           'color': 1., 'roughness': 0.})
    # E=1 at the original roughness. Filtering broadens the distribution,
    # while preserving the already calculated compensation.
    value, pdf = shader.eval_pdf(ctx, si, si.wi)
    dr.assert_allclose(pdf, 1. / (4 * math.pi))
    dr.assert_allclose(value, pdf)
