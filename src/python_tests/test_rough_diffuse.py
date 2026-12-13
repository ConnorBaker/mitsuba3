"""Blender 5.3 rough diffuse, including the full closure's color weight."""

import math

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


@pytest.mark.parametrize('roughness', [0., 5e-6, .4, .95])
@pytest.mark.parametrize('side', [-1., 1.])
def test_colored_rough_diffuse(variant_cuda_ad_rgb, roughness, side):
    albedo = np.array([.2, .5, .85])
    shader = mi.load_dict({
        'type': 'blender_principled', 'spec_ior_level': 0.,
        'base_color': {'type': 'rgb', 'value': albedo.tolist()},
        'diffuse_roughness': roughness, 'two_sided': True,
    })
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0, 0, side)
    ctx = mi.BSDFContext()
    value, pdf = shader.eval_pdf(ctx, si, si.wi, True)

    # At normal incidence G(1)=0 and the azimuth term vanishes.
    # Evaluate the closed form independently of the runtime lobe.
    p = math.pi
    sigma = 0. if roughness < 1e-5 else roughness
    a = 1 / (p + sigma * (p / 2 - 2 / 3))
    e = a * (p + sigma * (2 * p - 5.6) / 3)
    if sigma == 0:
        expected = albedo / p
    else:
        ms = albedo * e / (p * (1 - e) * (1 - albedo * (1 - e)))
        expected = albedo * (a + ms * (1 - a * p) ** 2)
    dr.assert_allclose(value, expected.tolist(), atol=1e-6)
    dr.assert_allclose(pdf, 1 / p, atol=1e-6)
    dr.assert_allclose(shader.eval(ctx, si, -si.wi, True), 0., atol=1e-6)


def _oren_nayar(cos_i, cos_o, tangent_dot, color, sigma):
    """Independent scalar version of Cycles' improved Oren–Nayar intensity."""
    p = math.pi

    def g(c):
        if c < 1e-6:
            return p / 2 - 2 / 3 - c
        s = math.sqrt(1 - c * c)
        return s * (math.acos(c) - 2 / 3 - s * c) + 2 / 3 * s / c * (1 - s**3)

    a = 1 / (p + sigma * (p / 2 - 2 / 3))
    b = sigma * a
    average = a * p + b * (2 * p - 5.6) / 3
    multiple = color * average / (p * (1 - average) * (1 - color * (1 - average)))
    multiple *= (1 - a * p - b * g(cos_i)) * (1 - a * p - b * g(cos_o))
    if tangent_dot > 0:
        tangent_dot /= max(cos_i, cos_o) + np.finfo(np.float32).tiny
    return cos_o * (a + b * tangent_dot + multiple)


@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('tangent', [
    (0., 0., 0.), (0., 0., 1.), (1., 0., 0.), (-.3, .4, .2),
])
def test_rough_diffuse_frame_invariance(variant_cuda_ad_rgb, side, tangent):
    """The azimuth dot product must be finite even with a collapsed UV axis."""
    color = np.array([.2, .5, .85])
    shader = mi.load_dict({'type': 'blender_principled', 'spec_ior_level': 0.,
                           'base_color': {'type': 'rgb', 'value': color.tolist()},
                           'diffuse_roughness': .95, 'two_sided': True})
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(.6, 0., side * .8)
    si.dp_du = mi.Vector3f(*tangent)
    for x in (-.36, .36):
        wo = mi.Vector3f(x, .48, side * .8)
        value, pdf = shader.eval_pdf(mi.BSDFContext(), si, wo, True)
        expected = color * _oren_nayar(.8, .8, .6 * x, color, .95)
        dr.assert_allclose(value, expected.tolist(), atol=1e-6, rtol=1e-5)
        dr.assert_allclose(pdf, .8 / math.pi, atol=1e-6, rtol=1e-5)


def test_rough_diffuse_joint_grazing_limit(variant_cuda_ad_rgb):
    from mitsuba.python.ad.bsdfs.lobes import OrenNayarLobe

    color = np.array([.25, .55, .9])
    c = 1.e-8
    wi = mi.Vector3f(1., 0., c)
    value, pdf = OrenNayarLobe.eval_pdf(wi, wi, mi.Color3f(*color.tolist()), mi.Float(.4))
    expected = _oren_nayar(c, c, 1., color, .4)
    dr.assert_allclose(value, expected.tolist(), atol=1e-6, rtol=1e-5)
    dr.assert_allclose(pdf, c / math.pi, atol=1e-13, rtol=1e-5)
