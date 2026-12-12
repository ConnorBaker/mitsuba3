"""Checks for F82 energy and GGX roughness propagation into ray differentials."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def test_f82_gamut_and_integral(variant_cuda_ad_rgb):
    from mitsuba.python.ad.bsdfs.lobes import fresnel_f82_average, fresnel_f82_tint
    count = 8192
    mu = (dr.arange(mi.Float, count) + .5) / count
    dark = fresnel_f82_tint(mu, mi.Color3f(0), mi.Color3f(0))
    assert dr.all((dark >= 0) & (dark <= 1), axis=None)
    base = mi.Color3f(.53, .77, .95)
    tint = mi.Color3f(.86, .91, 1)
    numerical = dr.mean(2 * mu * fresnel_f82_tint(mu, base, tint), axis=1)
    assert dr.allclose(numerical, fresnel_f82_average(base, tint), atol=2e-6)


@pytest.mark.parametrize('transmission', [False, True])
def test_sampled_roughness(variant_cuda_ad_rgb, transmission):
    bsdf = mi.load_dict({
        'type': 'open_pbr_surface', 'specular_roughness': .4,
        'base_metalness': float(not transmission),
        'transmission_weight': float(transmission),
    })
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wi = mi.Vector3f(0, 0, 1)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.dp_du = mi.Vector3f(1, 0, 0)
    sample, _ = bsdf.sample(mi.BSDFContext(), si, .7, [.1, .25], True)
    assert sample.pdf[0] > 0
    assert math.isclose(sample.sampled_roughness_squared[0], .4**4, rel_tol=1e-5)
