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
