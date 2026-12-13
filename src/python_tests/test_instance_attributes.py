"""Per-vertex fields on static and moving instances, with and without UVs."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


@pytest.mark.parametrize('moving', [False, True])
@pytest.mark.parametrize('mode', ['none', 'skewed', 'collapsed', 'duplicate', 'collinear', 'tiny'])
def test_transformed_attributes(variant_cuda_ad_rgb, moving, mode):
    mesh = mi.Mesh("with_attributes")
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    uvs = {
        'none': None,
        'skewed': np.array([[.5, 0], [1.5, .5], [1.5, -.5]], np.float32),
        'collapsed': np.full((3, 2), .25, np.float32),
        'duplicate': np.array([[0, 0], [.1, .1], [.1, .1]], np.float32),
        'collinear': np.array([[0, 0], [.1, .3], [.2, .6]], np.float32),
        'tiny': np.array([[0, 0], [1e-5, 0], [0, 1e-5]], np.float32),
    }[mode]
    mesh.from_corners(positions=positions, corner_vertex=np.arange(3, dtype=np.int32),
                      texcoords=uvs, attrs={'vertex_location': positions,
                                          'vertex_scalar': positions[:, 1].copy()})
    if moving:
        transform = mi.AnimatedTransform4f({
            0.: mi.ScalarAffineTransform4f().translate([2, -2, 0]),
            1.: mi.ScalarAffineTransform4f().translate([4, -2, 0]),
        })
        center = (3.25, -1.625)
        sensor = {'type': 'perspective', 'shutter_open': 0., 'shutter_close': 1.}
    else:
        transform = mi.ScalarTransform4f().translate([3, -2, 0]).scale([-2, 4, 1])
        center = (2.5, -.5)
        sensor = {'type': 'perspective'}
    scene = mi.load_dict({
        'type': 'scene', 'sensor': sensor,
        'group': {'type': 'shapegroup', 'mesh': mesh},
        'obj': {'type': 'instance', 'to_world': transform,
                'shape': {'type': 'ref', 'id': 'group'}},
    })
    ray = mi.Ray3f(mi.Point3f(*center, 1.), mi.Vector3f(0, 0, -1))
    ray.time = .5
    si = scene.ray_intersect(ray)
    assert dr.all(si.is_valid() & (si.instance_index != 0))
    dr.assert_allclose(si.instance_prim_uv, [.25, .375], atol=1e-5)
    field = mi.load_dict({'type': 'texture_coordinate', 'channel': 'Generated',
                          'generated_attribute': 'vertex_location'})
    dr.assert_allclose(field.eval_3(si, True), [.25, .375, 0], atol=1e-5)
    dr.assert_allclose(si.shape.eval_attribute_1('vertex_scalar', si, True), .375, atol=1e-5)
    # A finite-difference sample follows the UV basis even on a collapsed map.
    du = 2.e-7 if mode == 'tiny' else .02
    dv = .01 if mode == 'skewed' else 0.
    si.uv += mi.Vector2f(du, dv)
    si.p += si.dp_du * du + si.dp_dv * dv
    dr.assert_allclose(field.eval_3(si, True), [.27, .375, 0], atol=1e-5)


def test_position_driven_bump(variant_cuda_ad_rgb):
    # Height = position.x has unit slope independently of the UV scale.
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f(.25, .35, 0)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.dp_du = mi.Vector3f(2, 0, 0)
    si.dp_dv = mi.Vector3f(0, .5, 0)
    texture = mi.load_dict({
        'type': 'bump', 'distance': .5, 'filter_width': .2, 'uv_step': .02,
        'height': {'type': 'math', 'expr': 'in[0].r',
                   'in0': {'type': 'blender_geometry', 'channel': 'Position'}},
    })
    normal = 2 * texture.eval_3(si, True) - 1
    dr.assert_allclose(normal, si.to_local(dr.normalize(mi.Vector3f(-.5, 0, 1))), atol=1e-4)
