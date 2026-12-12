"""Cycles-style path truncation requires explicit opt-in.

Keep rejecting bare keys in old files. The tests below compare the per-lobe
stopping point to an independent global-depth ladder on diffuse geometry.
The transparent path budget is tested in test_transparent_boundaries.py.
"""

import pytest
import numpy as np
import mitsuba as mi

RES = 32
SPP = 64
# The two arms are the same computation; measured run-to-run nondeterminism ~5e-8/px.
RTOL = 1e-5

LOBE_KEYS = ["diffuse_max_depth", "glossy_max_depth", "transmission_max_depth"]


def _scene_dict(**integrator):
    d = mi.cornell_box()
    d['integrator'] = dict(type='path', **integrator)
    d['sensor']['film']['width'] = RES
    d['sensor']['film']['height'] = RES
    d['sensor']['sampler']['sample_count'] = SPP
    return d


def _render(**integrator):
    return float(np.asarray(
        mi.render(mi.load_dict(_scene_dict(**integrator)), spp=SPP)).mean())


@pytest.mark.parametrize("key", LOBE_KEYS)
def test01_bare_budget_keys_are_refused_by_name(variant_scalar_rgb, key):
    """A scene naming a removed budget must fail to LOAD, and the error must name the key
    and point at the remedy -- a reader holding an old exported scene gets the migration
    instruction in the traceback, not a silently different image."""
    with pytest.raises(RuntimeError, match=key):
        mi.load_dict(_scene_dict(max_depth=6, **{key: 4}))


def test02_the_refusal_is_targeted(variant_scalar_rgb):
    """NEGATIVE CONTROL: `transparent_max_depth` is kept, so it must still load and render.
    Without this, test01 is satisfied by a constructor that refuses every unknown key --
    a gate that can only say no proves nothing by saying it."""
    val = _render(max_depth=6, transparent_max_depth=8)
    assert np.isfinite(val) and val > 0.0


def test03_explicit_default_is_inert(variants_all_rgb):
    """`transparent_max_depth = -1` spelled out must equal not mentioning it, in every
    variant -- the guard on every scene that does not use the feature."""
    assert _render(max_depth=6, transparent_max_depth=-1) == \
        pytest.approx(_render(max_depth=6), rel=RTOL)


@pytest.mark.parametrize("key", LOBE_KEYS)
def test04_invalid_limits(variants_all_rgb, key):
    with pytest.raises(RuntimeError, match=key):
        mi.load_dict(_scene_dict(cycles_lobe_limits=True, **{key: -2}))


@pytest.mark.parametrize("limit", [0, 1, 2])
def test05_diffuse_bounce_ladder(variants_all_rgb, limit):
    # In this diffuse-only scene, n indirect bounces admit n + 1
    # scatter events and the terminal emitter (Mitsuba max_depth n+2).
    measured = _render(max_depth=7, cycles_lobe_limits=True,
                       diffuse_max_depth=limit, glossy_max_depth=0,
                       transmission_max_depth=0)
    assert measured == pytest.approx(_render(max_depth=limit + 2), rel=RTOL)


def test06_unlimited_and_inactive_lobes(variants_all_rgb):
    baseline = _render(max_depth=6)
    assert _render(max_depth=6, cycles_lobe_limits=True,
                   **dict.fromkeys(LOBE_KEYS, -1)) == pytest.approx(baseline, rel=RTOL)
    assert _render(max_depth=6, cycles_lobe_limits=True, glossy_max_depth=0,
                   transmission_max_depth=0) == pytest.approx(baseline, rel=RTOL)


def _coverage(objects, **kwargs):
    scene = mi.load_dict({
        'type': 'scene',
        'sensor': {'type': 'orthographic',
                   'to_world': mi.ScalarTransform4f().look_at(
                       origin=[0, 0, 2], target=[0, 0, 0], up=[0, 1, 0]),
                   'film': {'type': 'hdrfilm', 'pixel_format': 'rgba',
                            'height': 8, 'width': 8, 'rfilter': {'type': 'box'}}},
        'world': {'type': 'constant', 'radiance': 1.0},
        'integrator': {'type': 'path', 'rr_depth': 12, **kwargs},
        **objects
    })
    image = np.asarray(mi.render(scene, spp=32, seed=8))
    assert image.shape == (8, 8, 4)
    assert np.isfinite(image).all()
    return image


def _plate(bsdf, z=0, down=False):
    transform = mi.ScalarTransform4f().translate([0, 0, z]).scale(2)
    if down:
        transform = transform.rotate([1, 0, 0], 180)
    return {'type': 'rectangle', 'bsdf': bsdf, 'to_world': transform}


@pytest.mark.parametrize('through_pane', [False, True])
def test07_transparent_misses(variants_all_rgb, through_pane):
    objects = {'pane': _plate({'type': 'null'}, 1)} if through_pane else {}
    assert np.allclose(_coverage(objects), 1)
    assert np.allclose(_coverage(objects, film_transparent=True), 0)
    # A mirror retains camera visibility, yet the reflected sky is light.
    objects['mirror'] = _plate({'type': 'conductor', 'material': 'none'})
    assert np.allclose(_coverage(objects, film_transparent=True,
                                 cycles_lobe_limits=True, glossy_max_depth=0), 1)


def test08_opaque_coverage_and_light(variants_all_rgb):
    objects = {'floor': _plate({'type': 'diffuse', 'reflectance': 0.5})}
    opaque = _coverage(objects)
    assert np.mean(opaque[..., 0]) > 0.35
    assert np.allclose(_coverage(objects, film_transparent=True), opaque, atol=1e-5)
    assert np.allclose(_coverage(objects, film_transparent=True, max_depth=1),
                       [0, 0, 0, 1])
    objects['floor']['emitter'] = {'type': 'area', 'radiance': 0.5}
    assert np.allclose(_coverage(objects, film_transparent=True, max_depth=1),
                       [0.5, 0.5, 0.5, 1])


@pytest.mark.parametrize("reflect", [True, False])
def test09_charge_only_sampled_lobe(variants_all_rgb, reflect):
    # The camera looks through a null pane. A mirror redirects the ray
    # behind it. An index-matched dielectric redirects it to the far wall.
    bsdf = ({'type': 'conductor', 'material': 'none'} if reflect else
            {'type': 'dielectric', 'int_ior': 1.0, 'ext_ior': 1.0})
    objects = {'plate': _plate(bsdf), 'pane': _plate({'type': 'null'}, 1),
               'wall': _plate({'type': 'diffuse'}, 3 if reflect else -1, reflect)}
    key = 'glossy_max_depth' if reflect else 'transmission_max_depth'
    other = 'transmission_max_depth' if reflect else 'glossy_max_depth'
    args = {'cycles_lobe_limits': True, other: 0, 'max_depth': 4}
    blocked = _coverage(objects, **args, **{key: 0})
    unblocked = _coverage(objects, **args, **{key: 1})
    assert np.allclose(blocked, [0, 0, 0, 1])
    assert np.mean(unblocked[..., 0]) > 0.01
    objects['wall']['emitter'] = {'type': 'area', 'radiance': 0.25}
    assert np.allclose(_coverage(objects, **args, **{key: 0}), [0.25, 0.25, 0.25, 1])
