"""Absolute directions, linear strength, and Cycles' separate backface flips."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _normal(rgb, **options):
    return mi.load_dict({
        'type': 'blender_absolute_normal',
        'color': {'type': 'rgb', 'value': list(rgb)},
        **options,
    })


def _surface(normal=(0., 0., 1.)):
    si = dr.zeros(mi.SurfaceInteraction3f, 2)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(mi.Normal3f(*normal))
    si.wi = si.to_local(mi.Vector3f(0., 0., mi.Float([1., -1.])))
    return si


def _direction(field, si):
    return mi.Vector3f(field.eval_3(si, True)) * 2. - 1.


@pytest.mark.parametrize('legacy,directx', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('strength', [-.2, .4, 1., 1.45])
def test_absolute_normal_strength(variant_cuda_ad_rgb, legacy, directx, strength):
    # Deliberate shear, translation and reflection. Transforming a vector,
    # normalizing in the wrong order or blending in tangent space all fail.
    matrix = np.array([[-2., .2, .5, 8.], [.3, 1.4, 0., -5.],
                       [0., -.1, .7, -.8], [0., 0., 0., 1.]])
    field = _normal((.65, .9, .8), to_world=mi.ScalarTransform4f(matrix.tolist()),
                    strength=strength, paired_frame=True, legacy=legacy, directx=directx)
    si = _surface((.6, 0., .8))
    target = np.array([.3, -.8 if directx != legacy else .8, -.6 if legacy else .6])
    target = np.linalg.solve(matrix[:3, :3].T, target)
    target /= np.linalg.norm(target)
    base = np.array([.6, 0., .8])
    expected = base + max(strength, 0.) * (target - base)
    expected /= np.linalg.norm(expected)
    v = _direction(field, si)
    v.z = dr.select(si.wi.z < 0., -v.z, v.z)
    np.testing.assert_allclose(np.array(si.to_world(v)), np.stack((expected, -expected), axis=1),
                               rtol=2.e-6, atol=3.e-6)


@pytest.mark.parametrize('rgb,strength', [((.5, .5, .5), 1.), ((.5, .5, 0.), .5)])
def test_absolute_normal_degenerate(variant_cuda_ad_rgb, rgb, strength):
    si = _surface()
    dr.assert_allclose(_direction(_normal(rgb, strength=strength), si), mi.Vector3f(0., 0., 1.))


def test_absolute_normal_geometric_side(variant_cuda_ad_rgb):
    si = _surface((.8, 0., .6))
    si.wi = si.to_local(mi.Vector3f(.8, 0., -.6))
    assert dr.all(si.wi.z > 0.)
    for paired in (False, True):
        field = _normal((.5, .5, 1.), paired_frame=paired)
        world = si.to_world(_direction(field, si))
        dr.assert_allclose(world, mi.Vector3f(0., 0., -1. if paired else 1.), atol=1.e-6)


def test_absolute_normal_bump_reference(variant_cuda_ad_rgb):
    si = _surface()
    field = _normal((.5, .5, 1.), strength=.5,
                    bump_reference={'type': 'rgb', 'value': [1., .5, .5]})
    dr.assert_allclose(_direction(field, si), dr.normalize(mi.Vector3f(1., 0., 1.)), atol=1.e-6)
    assert field.is_spatially_varying()
    assert 'strength.value' in mi.traverse(field)
