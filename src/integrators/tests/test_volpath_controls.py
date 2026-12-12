"""Transport checks for Blender scenes that mix surfaces and media."""
import math

import mitsuba as mi
import numpy as np
import pytest


def _scene(**integrator):
    return {
        'type': 'scene',
        'integrator': {'type': 'volpath', 'rr_depth': 32, **integrator},
        'sensor': {
            'type': 'orthographic',
            'to_world': mi.ScalarTransform4f().look_at(
                origin=[0, 0, 3], target=[0, 0, 0], up=[0, 1, 0]).scale(.25),
            'film': {'type': 'hdrfilm', 'width': 24, 'height': 24,
                     'pixel_format': 'rgba', 'rfilter': {'type': 'box'}}},
        'world': {'type': 'constant', 'radiance': 1.0}
    }


def _render(scene, spp=64):
    image = np.asarray(mi.render(mi.load_dict(scene), seed=912, spp=spp))
    assert np.isfinite(image).all()
    return image


def _slab(sigma_t, albedo):
    return {
        'type': 'cube', 'bsdf': {'type': 'null'},
        'interior': {'type': 'homogeneous', 'sigma_t': sigma_t, 'albedo': albedo},
    }


@pytest.mark.parametrize('key', ['volume_max_depth', 'diffuse_max_depth',
                                  'glossy_max_depth', 'transmission_max_depth'])
def test_requires_explicit_opt_in(variants_all_rgb, key):
    with pytest.raises(RuntimeError, match=key):
        mi.load_dict(_scene(**{key: 0}))
    with pytest.raises(RuntimeError, match=key):
        mi.load_dict(_scene(cycles_lobe_limits=True, **{key: -2}))


def test_surface_and_tracking_collisions(variants_all_rgb):
    # Deliberately loose majorant. Almost every ray undergoes multiple
    # tracking collisions even though many cross without real scattering.
    scene = _scene(cycles_lobe_limits=True, volume_max_depth=0,
                   max_depth=8, transparent_max_depth=3)
    field = {'type': 'gridvolume', 'grid': mi.VolumeGrid(
        np.full((4, 4, 4, 1), .5, np.float32)), 'max_value': 4.,
        'to_world': mi.ScalarTransform4f().translate([-1, -1, -1]).scale(2)}
    scene['box'] = {'type': 'cube', 'bsdf': {'type': 'null'}, 'interior': {
        'type': 'heterogeneous', 'sigma_t': field, 'albedo': 0.}}
    image = _render(scene, 384)
    assert image[..., :3].mean() == pytest.approx(math.exp(-1.), abs=.009)
    scene['integrator']['film_transparent'] = True
    image = _render(scene, 256)
    assert np.allclose(image[..., :3], 0)
    assert image[..., 3].mean() == pytest.approx(1. - math.exp(-1.), abs=.009)


@pytest.mark.parametrize('limit', [0, 1])
def test_volume_budget_matches_depth_ladder(variants_all_rgb, limit):
    # Only true phase scatters can increase depth in this scene.
    scene = _scene(cycles_lobe_limits=True, volume_max_depth=limit,
                   diffuse_max_depth=0, glossy_max_depth=0,
                   transmission_max_depth=0, max_depth=8)
    scene['box'] = _slab(0.8, .9)
    measured = _render(scene, 256)
    scene['integrator'].update(max_depth=limit + 2, volume_max_depth=-1)
    control = _render(scene, 256)
    assert control[..., 0].mean() > math.exp(-1.6) + .05
    np.testing.assert_allclose(measured.mean((0, 1)), control.mean((0, 1)), atol=.002)


@pytest.mark.parametrize('limit', [0, 1, 2])
def test_surface_equivalence(variants_all_rgb, limit):
    scene = mi.cornell_box()
    scene['sensor']['film'].update(width=32, height=32)
    scene['integrator'] = dict(type='volpath', cycles_lobe_limits=True, max_depth=7,
                               diffuse_max_depth=limit, rr_depth=16)
    limited = _render(scene)
    scene['integrator'].update(max_depth=limit + 2, diffuse_max_depth=-1)
    np.testing.assert_allclose(limited, _render(scene), atol=2e-5, rtol=2e-5)


def test_primary_and_reflected_environment(variants_all_rgb):
    scene = _scene(film_transparent=True, blur_glossy=1.,
                   cycles_lobe_limits=True, glossy_max_depth=0)
    scene['pane'] = {'type': 'rectangle', 'bsdf': {'type': 'null'},
                     'to_world': mi.ScalarTransform4f().translate([0, 0, 1])}
    assert np.allclose(_render(scene), 0)
    scene['mirror'] = {'type': 'rectangle',
                       'bsdf': {'type': 'conductor', 'material': 'none'}}
    assert np.allclose(_render(scene), 1)
    scene['integrator']['transparent_max_depth'] = 1
    assert not _render(scene)[..., :3].any()
