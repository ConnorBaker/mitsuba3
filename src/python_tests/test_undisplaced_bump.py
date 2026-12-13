"""Full pre-displacement differentials on a deformed, transformed triangle."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _hit(scale, lift, *, uv):
    mesh = mi.Mesh('diced')
    base = np.array([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]], 'f4')
    positions = np.array([[0., 0., 0.], [1., 0., lift], [0., 2., .2]], 'f4')
    mesh.from_corners(
        positions=positions, corner_vertex=np.arange(3, dtype=np.int32),
        texcoords=np.array([[0, 0], [1, 0], [0, 1]], 'f4') if uv else None,
        attrs={'vertex_blender_base_position': base,
               'vertex_blender_base_normal': np.tile(np.float32([0, 0, 1]), (3, 1))})
    mesh.add_attribute('face_blender_base_dpdu', [[2, 0, 0]])
    mesh.add_attribute('face_blender_base_dpdv', [[0, 3, 0]])
    transform = mi.ScalarTransform4f().translate([3, -2, .25]).scale(scale)
    scene = mi.load_dict({
        'type': 'scene',
        'group': {'type': 'shapegroup', 'mesh': mesh},
        'obj': {'type': 'instance', 'to_world': transform,
                'shape': {'type': 'ref', 'id': 'group'}},
        'sensor': {'type': 'perspective'},
    })
    ray = mi.Ray3f([3 + .3 * scale[0], -2 + .6 * scale[1], 7], [0, 0, -1])
    si = scene.ray_intersect(ray)
    assert dr.all(si.is_valid() & (si.instance_index != 0))
    return scene, si, transform


@pytest.mark.parametrize('space', ['object', 'world'])
@pytest.mark.parametrize('scale', [(1., 1., 1.), (2., .5, 3.), (-2., .5, 3.)])
@pytest.mark.parametrize('uv', [False, True])
def test_base_chart(variant_cuda_ad_rgb, scale, space, uv):
    for lift in (0., .5):
        scene, si, matrix = _hit(scale, lift, uv=uv)
        height = {'type': 'math', 'expr': 'in[0].r + .25 * in[0].g',
                  'in0': {'type': 'texture_coordinate', 'channel': 'UV'}}
        field = mi.load_dict({
            'type': 'bump', 'displacement_space': space, 'undisplaced': True,
            'to_world': matrix, 'height': height, 'displacement_scale': .25,
            'uv_step': .125,
        })
        original = np.asarray(si.p).copy()
        local = 2. * mi.Vector3f(field.eval_3(si, True)) - 1.
        # Height is u + .25 * (1 - v). The original spans are 2 and 3.
        # BOTH first builds the perturbed normal in the object's frame.
        factor = .25 * (scale[2] if space == 'object' else 1.)
        expected = np.array([-.5 * factor, factor / 12., 1.]) / np.asarray(scale)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(np.asarray(si.to_world(local)).ravel(), expected, atol=5.e-5)
        np.testing.assert_array_equal(np.asarray(si.p), original)
        assert scene is not None


@pytest.mark.parametrize(('kwargs', 'message'), [
    ({}, 'scalar displacement'),
    ({'displacement_space': 'world'}, 'object placement'),
    ({'displacement_space': 'world', 'normal': .5}, 'original mesh normal'),
])
def test_undisplaced_requires_an_unambiguous_graph(variant_cuda_ad_rgb, kwargs, message):
    with pytest.raises(Exception, match=message):
        mi.load_dict(dict(type='bump', undisplaced=True, **kwargs))
