"""Cycles 5.3.1 Principled surface and emission layer budgets."""

import math

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _interaction(mu):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(math.sqrt(1. - mu**2), 0., mu)
    si.dp_du = mi.Vector3f(1., 0., 0.)
    si.dp_dv = mi.Vector3f(0., 1., 0.)
    return si


def _rgb(values):
    return {'type': 'rgb', 'value': list(values)}


@pytest.mark.parametrize('mu,r,albedo', [
    # Independent trilinear readings from Blender's ggx_gen_schlick_ior_s
    # at (roughness, sqrt(mu), sqrt((1.5-1)/(1.5+1))), F0 = .04.
    (1., 0., .04), (.25, .5, .1482375653), (.05, 0., .75183854),
    (.1, .4, .27722595), (.4, .9, .06050873),
])
def test_coat_coverage(variant_cuda_ad_rgb, mu, r, albedo):
    bsdf = mi.load_dict({
        'type': 'blender_principled', 'cycles_tables': True, 'two_sided': True,
        'spec_ior_level': 0., 'base_color': 1., 'clearcoat': .5,
        'clearcoat_roughness': r, 'clearcoat_ior': 1.5,
        'clearcoat_tint': _rgb((0., .2, 1.)),
    })
    depth = 1.5 / math.sqrt(1.5**2 - 1. + mu**2)
    # The uncovered half stays unchanged even for a black channel, where
    # applying a separate, independent coverage to the tint loses energy.
    expected = .5 + .5 * (1. - albedo) * np.power([0., .2, 1.], depth)
    ctx = mi.BSDFContext()
    ctx.type_mask = +mi.BSDFFlags.DiffuseReflection
    for side in (1., -1.):
        si = _interaction(side * mu)
        wo = mi.Vector3f(0., 0., side)
        value, pdf = bsdf.eval_pdf(ctx, si, wo)
        dr.assert_allclose(value, (expected / math.pi).tolist(), atol=1.e-6)
        dr.assert_allclose(pdf, 1. / math.pi, atol=1.e-6)
