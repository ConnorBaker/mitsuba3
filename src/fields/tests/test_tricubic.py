"""Validate CUDA volume filtering against direct centered cardinal splines."""

import itertools

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _bspline(values, points):
    # Tensor product on a clamped lattice. Dr.Jit's accelerated version
    # groups the same 64 contributions into eight trilinear lookups.
    n = np.array(values.shape[2::-1])
    p = np.asarray(points) * n - .5
    left = np.floor(p).astype(int)
    total = np.zeros((len(points), values.shape[-1]))
    for delta in itertools.product((-1, 0, 1, 2), repeat=3):
        index = left + delta
        d = abs(p - index)
        w = (np.maximum(2 - d, 0) ** 3 - 4 * np.maximum(1 - d, 0) ** 3) / 6
        x, y, z = index.clip(0, n - 1).T
        total += np.prod(w, axis=1, keepdims=True) * values[z, y, x]
    return total


@pytest.mark.parametrize("channels", [1, 3, 6])
@pytest.mark.parametrize("accel", [False, True])
def test_clamped_tricubic(variant_cuda_ad_rgb, channels, accel):
    rng = np.random.default_rng(731)
    values = rng.uniform(.01, 1., (4, 6, 5, channels)).astype(np.float32)
    points = np.concatenate((
        rng.uniform(-.3, 1.3, (128, 3)),
        np.array([[0., 0., 0.], [.5, .5, .5], [1., 1., 1.], [.1, .25, .375]])))
    xform = mi.ScalarTransform4f().translate([2., -1., 3.]).scale([2., 3., 4.])
    field = mi.load_dict({"type": "gridvolume", "grid": mi.VolumeGrid(values),
                          "to_world": xform, "raw": True, "accel": accel,
                          "filter_type": "tricubic", "wrap_mode": "clamp"})
    it = dr.zeros(mi.Interaction3f, len(points))
    it.p = mi.Point3f(*(points * [2., 3., 4.] + [2., -1., 3.]).T)
    expected = _bspline(values, points)
    result = {1: field.eval_1, 3: field.eval_3, 6: field.eval_6}[channels](it)
    result = np.asarray(result).reshape((channels, -1)).T
    np.testing.assert_allclose(result, expected, atol=.004 if accel else 3e-6, rtol=0.)
    np.testing.assert_allclose(np.asarray(field.eval_n(it)).T, result, atol=1e-6)
    assert result.min() >= 0 and result.max() <= field.max() + 1e-6
    assert np.max(abs(np.array(field.eval_n(it, active=False)))) == 0.


def test_tricubic_support_and_edit(variant_cuda_ad_rgb):
    values = np.zeros((5, 5, 5, 1), np.float32)
    values[2, 2, 2] = 1.
    field = mi.load_dict({"type": "gridvolume", "data": mi.TensorXf(values),
                          "filter_type": "tricubic", "accel": False})
    it = dr.zeros(mi.Interaction3f, 3)
    it.p = mi.Point3f([.5, .8, .9], .5, .5)
    target = np.array([(2 / 3) ** 3, (2 / 3) ** 2 / 48, 0.])
    np.testing.assert_allclose(field.eval_1(it), target, atol=1e-6)
    params = mi.traverse(field)
    params["data"] = mi.TensorXf(values * 3.)
    params.update()
    assert field.max() == 3.
    np.testing.assert_allclose(field.eval_1(it), target * 3., atol=1e-6)
