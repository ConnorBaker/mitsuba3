"""Interpolation order and handedness on a named Blender UV chart."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


@pytest.mark.parametrize('orientation', [-1., 0., 1.])
def test_named_tangent(variant_cuda_ad_rgb, orientation):
    assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    points = np.float32([[0, 0, 0], [3, 0, 0], [0, 3, 0]])
    uv = np.float32([[0, 0], [1, 0], [0, 1]])
    normals = np.float32([[0, 0, 1], [0, -.6, .8], [.6, 0, .8]])
    # Interpolate the three unit-length tangents before constructing the bitangent.
    tangents = np.float32([[0, 1, 0], [0, .8, .6], [0, 1, 0]])
    mesh = mi.Mesh('named')
    mesh.from_corners(positions=points, corner_vertex=np.arange(3, dtype=np.int32),
                      normals=normals, texcoords=uv, attrs={
                          'vertex_base': normals, 'vertex_t': tangents,
                          'vertex_t_sign': np.full(3, orientation, dtype=np.float32)})
    matrix = np.float32([[-2., .25, .5, 2.], [.2, 1.3, 0., -1.],
                         [0., 0., .5, .25], [0., 0., 0., 1.]])
    transform = mi.ScalarTransform4f(matrix.tolist())
    scene = mi.load_dict({
        'type': 'scene', 'group': {'type': 'shapegroup', 'shape': mesh},
        'instance': {'type': 'instance', 'shape': {'type': 'ref', 'id': 'group'},
                     'to_world': transform}})
    center = (matrix @ np.float32([1., 1., 0., 1.]))[:3]
    ray = mi.Ray3f(mi.Point3f(*map(float, center + [0., 0., 1.])), mi.Vector3f(0., 0., -1.))
    si = scene.ray_intersect(ray)
    assert dr.all(si.is_valid())
    field = mi.load_dict({
        'type': 'blender_named_tangent', 'normal_attribute': 'vertex_base',
        'tangent_attribute': 'vertex_t', 'to_world': transform,
        'normal': {'type': 'rgb', 'value': [.75, .8, .9]}})
    decoded = mi.Vector3f(2. * field.eval_3(si, True) - 1.)
    if orientation == 0.:
        dr.assert_allclose(decoded, mi.Vector3f(0., 0., 1.))
        return
    base = normals.mean(axis=0)
    base /= np.linalg.norm(base)
    t = tangents.mean(axis=0)
    local = .5 * t + .6 * orientation * np.cross(base, t) + .8 * base
    expected = np.linalg.solve(matrix[:3, :3].T, local)
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(np.array(si.to_world(decoded)).ravel(), expected, atol=4e-6)
