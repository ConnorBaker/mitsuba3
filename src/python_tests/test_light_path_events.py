"""Check event propagation through surface, volume, and transparent queries."""

import drjit as dr
import mitsuba as mi
import pytest


def _field(event):
    return {'type': 'blender_light_path', 'channel': f'Is {event} Ray'}


def _pane(z, event, **extra):
    # A black absorber except for the requested fully transparent events.
    return {
        'type': 'rectangle',
        'to_world': mi.ScalarTransform4f().translate([0, 0, z]).scale(5),
        'bsdf': {
            'type': 'mask',
            'opacity': {'type': 'math', 'expr': '1 - in[0]', 'in0': _field(event)},
            'bsdf': {'type': 'diffuse', 'reflectance': 0.},
        },
        **extra,
    }


def test_event_bits(variant_cuda_ad_rgb):
    si = dr.zeros(mi.SurfaceInteraction3f, 5)
    si.ray_mask = mi.UInt32([0, int(mi.RayMask.All), int(mi.RayMask.Camera),
                             int(mi.RayMask.Glossy) | int(mi.RayMask.Transmission),
                             int(mi.RayMask.VolumeScatter)])
    for event, lane in [('Camera', 2), ('Glossy', 3), ('Transmission', 3), ('Volume Scatter', 4)]:
        expected = mi.Float([float(i == lane) for i in range(5)])
        actual = mi.load_dict(_field(event)).eval_1(si, True)
        dr.assert_allclose(actual, expected)
    with pytest.raises((RuntimeError, ValueError), match='unsupported channel'):
        mi.load_dict(_field('Singular'))


@pytest.mark.parametrize('filtered', [False, True])
def test_shadow_event(variant_cuda_ad_rgb, filtered):
    scene = mi.load_dict({'type': 'scene', 'shape': _pane(1, 'Shadow', visible_glossy=not filtered)})
    ray = mi.Ray3f(mi.Point3f(0, 0, 3), mi.Vector3f(0, 0, -1))
    shadow = int(mi.RayMask.Shadow) | int(mi.RayMask.Secondary)
    diffuse = int(mi.RayMask.Diffuse) | int(mi.RayMask.Secondary)
    for tag, expected in [(shadow, 1.), (diffuse, 0.)]:
        si = scene.ray_intersect(ray, int(mi.RayFlags.Default), ray_mask=tag)
        assert dr.all(si.is_valid()) and dr.all(si.ray_mask == tag)
        dr.assert_allclose(scene.ray_test_tr(ray, ray_mask=tag), expected)


@pytest.mark.parametrize('integrator', ['path', 'volpath'])
def test_transparent_budget(variant_cuda_ad_rgb, integrator):
    for limit, expected in [(1, 0.), (4, 1.)]:
        scene = mi.load_dict({
            'type': 'scene', 'front': _pane(1, 'Camera'), 'back': _pane(2, 'Camera'),
            'integrator': {'type': integrator, 'transparent_max_depth': limit, 'max_depth': 4},
            'sensor': {'type': 'perspective', 'fov': 30.,
                       'film': {'type': 'hdrfilm', 'width': 4, 'height': 4,
                                'rfilter': {'type': 'box'}}},
            'env': {'type': 'constant', 'radiance': 1.},
        })
        dr.assert_allclose(mi.render(scene, spp=4, seed=13), expected, atol=1e-5)
