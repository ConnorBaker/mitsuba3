"""Two-sided mapped normals share a world-space plane in Blender Cycles."""

import drjit as dr
import mitsuba as mi
import pytest


def _hit(side, flipped=False):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.sh_frame = mi.Frame3f(mi.Normal3f(0., 0., 1.))
    if flipped:
        si.sh_frame.t = -si.sh_frame.t
    si.n = mi.Normal3f(si.sh_frame.n)
    si.wi = mi.Vector3f(0., 0., side)
    si.dp_du, si.dp_dv = si.sh_frame.s, si.sh_frame.t
    return si


def _mapped():
    return {'type': 'blender_tangent',
            'normal': {'type': 'rgb', 'value': [.8, .5, .9]}}


@pytest.mark.parametrize('side', [1., -1.])
@pytest.mark.parametrize('flipped', [False, True])
def test_reflected_direction(variant_cuda_ad_rgb, side, flipped):
    si = _hit(side, flipped)
    params = {'type': 'blender_principled', 'two_sided': True, 'metallic': 1.,
              'base_color': .7, 'roughness': 0., 'cycles_tables': True,
              'normalmap': _mapped()}
    sample, weight = mi.load_dict(params).sample(mi.BSDFContext(), si, .2, [.31, .61])
    assert dr.all(sample.is_delta() & (sample.pdf > 0.))
    assert dr.all(dr.isfinite(weight))
    # N = (.6, 0, .8) on front, -N on back. Cycles reflection is
    # 2 dot(N,wi) N - wi, with no change to the physical mirror plane.
    dr.assert_allclose(sample.wo, mi.Vector3f(.96, 0., .28) * side, atol=4e-6)
    if side < 0.:
        legacy = mi.load_dict({**params, 'normalmap': _mapped()['normal']})
        old, _ = legacy.sample(mi.BSDFContext(), si, .2, [.31, .61])
        dr.assert_allclose(old.wo, mi.Vector3f(.96, 0., -.28), atol=4e-6)


@pytest.mark.parametrize('side', [1., -1.])
@pytest.mark.parametrize('geom', [1., -1.])
def test_geometric_and_shading_sides(variant_cuda_ad_rgb, side, geom):
    # At grazing incidence, smooth and actual triangle normals can
    # disagree on the incident side. Match each test independently.
    si = _hit(side)
    si.wi = dr.normalize(mi.Vector3f(.8 * geom, 0., .1 * side))
    si.n = mi.Normal3f(.6, 0., .8)
    tangent = mi.load_dict(_mapped())
    n = mi.Vector3f(2. * tangent.eval_3(si, True) - 1.)
    n.z *= side
    dr.assert_allclose(si.to_world(n), mi.Vector3f(.6, 0., .8) * geom, atol=2e-6)


def test_mixed_lobes_sample_and_evaluate_in_same_frame(variant_cuda_ad_rgb):
    bsdf = mi.load_dict({'type': 'blender_principled', 'two_sided': True,
                         'base_color': .5, 'roughness': .35,
                         'normalmap': _mapped(), 'clearcoat': .4,
                         'clearcoat_normalmap': _mapped(), 'clearcoat_roughness': .3,
                         'cycles_tables': True})
    si = _hit(-1.)
    u = (dr.arange(mi.Float, 128) + .5) / 128.
    ctx = mi.BSDFContext()
    bs, _ = bsdf.sample(ctx, si, u, [.24, .35])
    pdf = bsdf.pdf(ctx, si, bs.wo)
    keep = bs.pdf > 0.
    assert dr.any(keep)
    dr.assert_allclose(dr.select(keep, pdf, 0.), bs.pdf, atol=1e-5, rtol=2e-5)
