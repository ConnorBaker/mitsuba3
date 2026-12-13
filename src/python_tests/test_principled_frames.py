"""Mapped base and coat normals must request the mesh's UV tangent basis."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


@pytest.mark.parametrize('slot', ['normalmap', 'clearcoat_normalmap'])
def test_mirrored_tangent_basis(variant_cuda_ad_rgb, slot):
    params = {'type': 'blender_principled', 'clearcoat': .5}
    assert not mi.has_flag(mi.load_dict(params).flags(), mi.BSDFFlags.NormalMapped)
    params[slot] = {'type': 'rgb', 'value': [.75, .5, 1.]}
    bsdf = mi.load_dict(params)
    assert mi.has_flag(bsdf.flags(), mi.BSDFFlags.NormalMapped)
    mesh = mi.Mesh('flipped')
    mesh.from_corners(
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
        corner_vertex=np.arange(3, dtype=np.int32),
        texcoords=np.array([[0, 0], [0, 1], [1, 0]], np.float32))
    mesh.set_bsdf(bsdf)
    scene = mi.load_dict({'type': 'scene', 'surface': mesh})
    si = scene.ray_intersect(mi.Ray3f(mi.Point3f(.25, .25, 1), mi.Vector3f(0, 0, -1)))
    assert dr.all(si.is_valid() & si.frame_flipped)
    dr.assert_allclose(si.sh_frame.s, [0, 1, 0], atol=2e-4)
    dr.assert_allclose(si.sh_frame.t, [1, 0, 0], atol=2e-4)


def _normal(n):
    e = np.asarray(n) / np.linalg.norm(n)
    return {'type': 'rgb', 'value': (.5 * e + .5).tolist()}


def _hit(side):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(.28, 0., side * .96)
    si.dp_du = mi.Vector3f(1., 0., 0.)
    si.dp_dv = mi.Vector3f(0., 1., 0.)
    return si


@pytest.mark.parametrize('openpbr', [False, True])
@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('coverage,linked', [(.35, True), (.75, False), (1., True)])
def test_sheen_uses_coverage_normal(variant_cuda_ad_rgb, openpbr, side, coverage, linked):
    """Compare a coated surface to an isolated, independently tilted sheen."""
    base = np.array([.6, 0., .8])
    coat = np.array([-.6, 0., .8]) if linked else np.array([0., 0., 1.])
    expected = (1. - coverage) * base + coverage * coat
    if openpbr:
        params = {'type': 'open_pbr_surface', 'layer_model': 'openpbr_coat',
                  'fuzz_weight': 1., 'fuzz_roughness': .7, 'specular_weight': 0.}
        normal, coating, weight = 'geometry_normalmap', 'geometry_coat_normalmap', 'coat_weight'
    else:
        params = {'type': 'blender_principled', 'cycles_tables': True,
                  'sheen': 1., 'sheen_roughness': .7, 'spec_ior_level': 0.}
        normal, coating, weight = 'normalmap', 'clearcoat_normalmap', 'clearcoat'
    params['base_color'] = 0.
    reference = mi.load_dict({**params, normal: _normal(expected)})
    params.update({normal: _normal(base), weight: coverage})
    if linked:
        params[coating] = _normal(coat)
    actual = mi.load_dict(params)
    si, ctx = _hit(side), mi.BSDFContext()
    ctx.type_mask = +mi.BSDFFlags.DiffuseReflection
    for wo in (si.wi, mi.Vector3f(-.6, 0., .8 * side)):
        value, pdf = actual.eval_pdf(ctx, si, wo)
        ref, ref_pdf = reference.eval_pdf(ctx, si, wo)
        assert dr.all(dr.min(ref) > 0.)
        dr.assert_allclose(value, ref, rtol=2e-5, atol=1e-6)
        dr.assert_allclose(pdf, ref_pdf, rtol=2e-5, atol=1e-6)
    result, w = actual.sample(ctx, si, .45, [.5, .5])
    target, ref_w = reference.sample(ctx, si, .45, [.5, .5])
    assert dr.all(target.pdf > 0.)
    for a, b in [(result.wo, target.wo), (result.pdf, target.pdf), (w, ref_w)]:
        dr.assert_allclose(a, b, rtol=2e-5, atol=1e-6)


def test_coat_visibility_uses_its_own_normal(variant_cuda_ad_rgb):
    params = {'type': 'blender_principled', 'cycles_tables': True, 'base_color': 0.,
              'spec_ior_level': 0., 'clearcoat': 1., 'clearcoat_roughness': .3}
    plain = mi.load_dict(params)
    mapped = mi.load_dict({**params, 'normalmap': _normal([.8, 0., .6])})
    si, ctx = _hit(1.), mi.BSDFContext()
    wo = mi.Vector3f(-.8, 0., .6)
    # Behind the base normal, in front of the unperturbed coat.
    ref, expected_pdf = plain.eval_pdf(ctx, si, wo)
    assert dr.all(dr.min(ref) > 0.)
    value, pdf = mapped.eval_pdf(ctx, si, wo)
    dr.assert_allclose(value, ref, rtol=2e-5)
    dr.assert_allclose(pdf, expected_pdf, rtol=2e-5)
