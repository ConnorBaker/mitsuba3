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


@pytest.mark.parametrize('native', [False, True])
def test_layered_emission_sampling(variant_cuda_ad_rgb, native):
    assert mi.variant() == 'cuda_ad_rgb'
    color = np.array([2., 1., .25])
    field = {'type': 'blender_layered_emission', 'radiance': _rgb(color.tolist()),
             'sheen': .8, 'sheen_roughness': .5, 'openpbr_fuzz': native}
    if not native:
        field.update(sheen_tint=_rgb((.2, .1, .05)), clearcoat=.5,
                     clearcoat_roughness=0., clearcoat_ior=1.5,
                     clearcoat_tint=_rgb((0., .2, 1.)))
    scene = mi.load_dict({'type': 'scene', 'panel': {
        'type': 'rectangle', 'emitter': {'type': 'area', 'twosided': not native,
                                        'radiance': field}}})
    light, = scene.emitters()
    for side in (1., -1.):
        # Independent Adobe/Cycles LTC volume fit, roughness .5.
        for mu, albedo in ((1., .018645), (.5, .153873), (.1, .552059)):
            view = mi.Vector3f(math.sqrt(1. - mu**2), 0., side * mu)
            it = dr.zeros(mi.Interaction3f)
            it.p = mi.Point3f(view * 2.)
            si = scene.ray_intersect(mi.Ray3f(it.p, -view))
            assert dr.all(si.is_valid())
            direct = light.eval(si)
            ds, weight = light.sample_direction(it, [.5, .5])
            dr.assert_allclose(light.eval_direction(it, ds), direct, atol=3.e-6)
            dr.assert_allclose(weight * ds.pdf, direct, atol=3.e-6)
            if native:
                expected = color * (1. - .8 * albedo) * (side > 0.)
                dr.assert_allclose(direct, expected.tolist(), atol=3.e-6)
            else:
                # A black coat channel only transmits the uncovered half.
                expected = color[0] * .5 * (1. - .8 * .2 * albedo)
                dr.assert_allclose(direct[0], float(expected), atol=3.e-6)
                if mu == 1.:
                    expected = color * (.5 + .5 * .96 * np.array([0., .2, 1.]))
                    expected *= 1. - .8 * .2 * albedo
                    dr.assert_allclose(direct, expected.tolist(), atol=3.e-6)
    # Reconstruct the opposite ray to check sample_spectrum's view, across
    # both hemispheres and the extra factor of two in two-sided sampling.
    for u in (.13, .25, .56, .79):
        ray, weight = light.sample_ray(0., .5, [.5, .5], [u, .31])
        si = scene.ray_intersect(mi.Ray3f(ray.o + ray.d, -ray.d))
        assert dr.all(si.is_valid())
        dr.assert_allclose(weight, light.eval(si) * (4. * math.pi * (1 if native else 2)),
                           rtol=1.e-5, atol=1.e-5)
