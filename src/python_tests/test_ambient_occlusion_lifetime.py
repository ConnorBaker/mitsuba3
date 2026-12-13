"""CUDA virtual calls can trace material instances from other live scenes."""

import gc
import weakref

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _scene():
    tex = mi.load_dict({'type': 'ambient_occlusion', 'channel': 'AO', 'samples': 2})
    scene = mi.load_dict({
        'type': 'scene',
        'integrator': {'type': 'path', 'max_depth': 2},
        'sensor': {'type': 'perspective', 'fov': 35,
                   'to_world': mi.ScalarTransform4f().look_at(
                       origin=[0, 0, 2], target=[0, 0, 0], up=[0, 1, 0]),
                   'film': {'type': 'hdrfilm', 'width': 8, 'height': 8}},
        'wall': {'type': 'rectangle',
                 'bsdf': {'type': 'diffuse', 'reflectance': tex}},
        'sky': {'type': 'constant'},
    })
    return scene, tex


def test_ao_binding_lifetime(variant_cuda_ad_rgb):
    from mitsuba.python.plugins.textures import ambient_occlusion as ao

    scene, tex = _scene()
    si = dr.zeros(mi.SurfaceInteraction3f)
    assert ao.pending_count() == 1
    with pytest.raises(RuntimeError, match='before a scene was bound'):
        tex.eval_1(si)
    with ao.bound_scene(scene) as count:
        assert count == 1 and tex.scene is scene
        assert ao.pending_count() == 0 and ao.bound_count() == 1
    with pytest.raises(RuntimeError, match='before a scene was bound'):
        tex.eval_1(si)
    with ao.bound_scene(scene) as count:
        assert count == 1 and tex.scene is scene
    scene_ref = weakref.ref(scene)
    del scene
    gc.collect()
    assert scene_ref() is None and tex.scene is None
    assert ao.bound_count() == 0
    assert ao.pending_count() == 0


def test_ao_release_and_trace_another_scene(variant_cuda_ad_rgb):
    from mitsuba.python.plugins.textures import ambient_occlusion as ao

    # Keep the first scene alive while tracing the second one, as happens
    # when callers keep a converted scene around and then use Blender F12.
    first, first_tex = _scene()
    with ao.bound_scene(first):
        image = np.array(mi.render(first, spp=4, seed=4))
        assert np.isfinite(image).all() and image.max() > 0
    second, second_tex = _scene()
    with ao.bound_scene(second):
        assert first_tex.scene is None and second_tex.scene is second
        other = np.array(mi.render(second, spp=4, seed=4))
        assert np.isfinite(other).all() and other.max() > 0
    assert ao.bound_count() == 0
    assert first_tex.scene is None and second_tex.scene is None
    with ao.bound_scene(first):
        assert first_tex.scene is first and second_tex.scene is None
