"""CUDA probes of Cycles' scalar Displacement -> automatic Bump path."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _hit():
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0, 0, 1)
    si.dp_du = mi.Vector3f(1, 0, 0)
    si.dp_dv = mi.Vector3f(0, 1, 0)
    si.p = mi.Point3f(.25, .35, 0)
    return si


def _position(expr):
    return {'type': 'math', 'expr': expr,
            'in0': {'type': 'blender_geometry', 'channel': 'Position'}}


def _params(**kwargs):
    return {'type': 'bump', 'displacement_space': 'world',
            'height': _position('in[0].r'), 'uv_step': .125,
            'filter_width': .1, **kwargs}


@pytest.mark.parametrize('space', ['world', 'object'])
@pytest.mark.parametrize('normal', ['mesh', 'tangent', 'vector', 'zero'])
def test_projected_displacement(variant_cuda_ad_rgb, space, normal):
    # kernel/svm/displace.h::svm_node_displacement computes a vector.
    # shader_graph.cpp projects that vector onto the shading normal.
    si = _hit()
    m = np.array([[2., 0., .5], [.25, -3., 0.], [1., 0., 4.]])
    matrix = np.eye(4)
    matrix[:3, :3] = m
    matrix[:3, 3] = [3., -9., 2.]
    params = _params(displacement_space=space)
    direction = np.array([0., 0., 1.])
    if normal == 'tangent':
        params['displacement_normal'] = {'type': 'rgb', 'value': [1., .5, 1.]}
        direction = np.array([1., 0., 1.]) / np.sqrt(2.)
    elif normal == 'vector':
        # Raw vector input retains length and undergoes the Blender-axis
        # rotation. World-space scale therefore includes a factor of -2.
        params['displacement_vector'] = _position('rgb(1, -2, in[0].b)')
        params['from_blender'] = mi.ScalarTransform4f().rotate([1, 0, 0], 90.)
        direction = np.array([1., 0., -2.])
    elif normal == 'zero':
        params['displacement_vector'] = 0.
        direction = np.zeros(3)
    if space == 'object':
        params['to_world'] = mi.ScalarTransform4f(matrix.tolist())
        local = m.T @ direction
        direction = m @ local / (np.linalg.norm(local) or 1.)
    field = mi.load_dict(params)
    result = si.to_world(mi.Vector3f(field.eval_3(si, True) * 2. - 1.))
    expected = dr.normalize(mi.Vector3f(-float(direction[2]), 0., 1.))
    dr.assert_allclose(result, expected, atol=3e-5)


def test_varying_midlevel_scale_and_direction(variant_cuda_ad_rgb):
    si = _hit()
    field = mi.load_dict(_params(
        midlevel=_position('in[0].g'),
        displacement_scale=_position('2 * in[0].r'),
        displacement_vector=_position('rgb(0, 0, 1 + in[0].g)')))
    # Cycles offsets all three input graphs at each tap. A center-only
    # scale, a post-difference offset or a central difference all fail.
    def h(p):
        x, y = p
        return (x - y) * (2. * x) * (1. + y)
    frame = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2.)
    step = .125 * .1
    p = np.array([.25, .35])
    dh = np.array([h(p + e * step) - h(p) for e in frame]) / step
    gradient = dh @ frame
    expected = dr.normalize(mi.Vector3f(*(-gradient).tolist(), 1.))
    result = si.to_world(mi.Vector3f(field.eval_3(si, True) * 2. - 1.))
    dr.assert_allclose(result, expected, atol=3e-5)


@pytest.mark.parametrize('override', [False, True])
def test_closure_and_reference_normals(variant_cuda_ad_rgb, override):
    si = _hit()
    params = {'type': 'blender_principled', 'clearcoat': .25,
              'bump_reference': _params(), 'spec_ior_level': 0.}
    if override:
        params['normalmap'] = {'type': 'rgb', 'value': [.5, .5, 1.]}
    bsdf = mi.load_dict(params)
    attr = bsdf.fetch_attributes(si, True)
    normal = dr.normalize(mi.Vector3f(-1., 0., 1.))
    dr.assert_allclose(attr.bump_reference, normal, atol=2e-5)
    dr.assert_allclose(attr.clearcoat_normal * 2. - 1., normal, atol=2e-5)
    base = mi.Vector3f(0., 0., 1.) if override else normal
    dr.assert_allclose(attr.normal * 2. - 1., base, atol=2e-5)
    # A ray above the mesh but below the auto-bumped normal fails the
    # terminator check of an explicit flat normal.
    wo = dr.normalize(mi.Vector3f(1., 0., .25))
    keep, soft = bsdf._bump_shadowing(mi.Frame3f(mi.Normal3f(base)),
                                      wo, attr.bump_reference)
    assert bool(dr.all(keep)) != override
    if not override:
        dr.assert_allclose(soft, 1.)


def test_geometry_and_layer_weight(variant_cuda_ad_rgb):
    si = _hit()
    geometry = mi.load_dict({'type': 'blender_geometry', 'channel': 'Normal',
                             'bump_reference': _params()})
    facing = mi.load_dict({'type': 'layer_weight', 'weight_type': 'FACING',
                           'bump_reference': _params()})
    dr.assert_allclose(geometry.eval_3(si, True),
                       dr.normalize(mi.Vector3f(-1., 0., 1.)), atol=2e-5)
    dr.assert_allclose(facing.eval_1(si, True), 1. - 2.**-.5, atol=2e-5)


@pytest.mark.parametrize('kwargs,reason', [
    ({'displacement_space': 'tangent'}, 'object or world'),
    ({'displacement_normal': 1., 'displacement_vector': 1.}, 'one displacement'),
])
def test_ambiguous_displacement_is_refused(variant_cuda_ad_rgb, kwargs, reason):
    with pytest.raises((ValueError, RuntimeError), match=reason):
        mi.load_dict(_params(**kwargs))


def test_only_selected_glossy_lobe_can_bypass_bump_horizon(variant_cuda_ad_rgb):
    # SetNormal tilts the reference toward -X. The material explicitly
    # uses a flat closure normal. A direction toward +X may lie above the
    # mesh and the closure yet below the displaced surface.
    bsdf = mi.load_dict({
        'type': 'blender_principled', 'cycles_tables': True,
        'bump_reference': _params(),
        'normalmap': {'type': 'rgb', 'value': [.5, .5, 1.]},
        'roughness': .8, 'spec_ior_level': .5
    })
    si = _hit()
    ctx = mi.BSDFContext()
    i = dr.arange(mi.UInt32, 4096)
    u = mi.Point2f((mi.Float(i % 64) + .5) / 64,
                   (mi.Float(i // 64) + .5) / 64)
    for choice, kind in [(0., mi.BSDFFlags.DiffuseReflection),
                         (.99999, mi.BSDFFlags.GlossyReflection)]:
        bs, weight = bsdf.sample(ctx, si, mi.Float(choice), u)
        dark = ((bs.sampled_type == +kind) & (bs.wo.x > bs.wo.z + .01)
                & (bs.wo.z > .01))
        assert dr.any(dark)
        value, pdf = bsdf.eval_pdf(ctx, si, bs.wo)
        assert dr.all(~dark | ((pdf == 0.) & (dr.max(value) == 0.)))
        assert dr.all(~dark | (bs.pdf > 0.))
        if kind == mi.BSDFFlags.DiffuseReflection:
            assert dr.all(~dark | (dr.max(weight) == 0.))
        else:
            assert dr.all(~dark | (dr.min(weight) > 0.))


@pytest.mark.parametrize('side', [1., -1.])
@pytest.mark.parametrize('metallic', [0., 1.])
def test_sample_rejects_crossing_the_mesh_but_eval_uses_shading_normal(
        variant_cuda_ad_rgb, side, metallic):
    bsdf = mi.load_dict({'type': 'blender_principled', 'cycles_tables': True,
                         'roughness': .8, 'metallic': metallic, 'spec_ior_level': 0.})
    si = _hit()
    si.wi.z = side
    ctx = mi.BSDFContext()
    i = dr.arange(mi.UInt32, 4096)
    u = mi.Point2f((mi.Float(i % 64) + .5) / 64,
                   (mi.Float(i // 64) + .5) / 64)
    flat, _ = bsdf.sample(ctx, si, mi.Float(.3), u)
    # Retain the smooth frame. Only the triangle's normal changes.
    si.n = dr.normalize(mi.Normal3f(1., 0., 1.))
    crossed = (flat.pdf > 0.) & (side * dr.dot(si.n, flat.wo) < -.01)
    above = (flat.pdf > 0.) & (side * dr.dot(si.n, flat.wo) > .01)
    assert dr.any(crossed) and dr.any(above)
    value, density = bsdf.eval_pdf(ctx, si, flat.wo)
    assert dr.all(~crossed | ((density > 0.) & (dr.max(value) > 0.)))
    sample, weight = bsdf.sample(ctx, si, mi.Float(.3), u)
    assert dr.all(~crossed | ((sample.pdf == 0.) & (dr.max(weight) == 0.)))
    assert dr.all(~above | ((sample.pdf > 0.) & (dr.max(weight) > 0.)))
