"""Evaluate the paired Blender coordinate field on CUDA surface points."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


MATRIX = [[-2., .75, 0., 3.], [0., .5, 0., 1.], [0., 0., 2., -4.], [0., 0., 0., 1.]]


def _surface():
    si = dr.zeros(mi.SurfaceInteraction3f, 3)
    si.p = mi.Point3f([1., 2., 0.], [-1., 3., 0.], [.25, -2., 0.])
    return si


def _load(channel, **kw):
    return mi.load_dict({'type': 'blender_transform', 'channel': channel,
                         'transform': mi.ScalarTransform4f(MATRIX), **kw})


@pytest.mark.parametrize('channel', ['POINT', 'VECTOR', 'NORMAL'])
def test_transform(variant_cuda_ad_rgb, channel):
    si = _surface()
    field = _load(channel, vector={'type': 'blender_geometry', 'channel': 'Position'})
    x, transform = np.asarray(si.p), np.asarray(MATRIX)
    linear = transform[:3, :3]
    expected = linear @ x
    if channel == 'POINT':
        expected += transform[:3, 3, None]
    if channel == 'NORMAL':
        expected = np.linalg.inv(linear).T @ x
        length = np.linalg.norm(expected, axis=0)
        expected /= np.where(length > 0, length, 1.)
    np.testing.assert_allclose(field.eval_3(si, True), expected, atol=2.e-6)
    np.testing.assert_allclose(field.eval_1(si, True), expected.mean(axis=0), atol=2.e-6)


@pytest.mark.parametrize('channel', ['View Vector', 'View Distance', 'View Z Depth', 'Camera'])
def test_camera_data(variant_cuda_ad_rgb, channel):
    si = _surface()
    field = _load(channel)
    matrix = np.asarray(MATRIX)
    p = matrix[:3, :3] @ np.asarray(si.p) + matrix[:3, 3, None]
    distance = np.linalg.norm(p, axis=0)
    expected = {'View Vector': p / distance, 'View Distance': distance,
                'View Z Depth': p[2], 'Camera': p}[channel]
    if expected.ndim == 1:
        np.testing.assert_allclose(field.eval_1(si, True), expected, atol=2.e-6)
        expected = np.broadcast_to(expected, p.shape)
    np.testing.assert_allclose(field.eval_3(si, True), expected, atol=2.e-6)


def test_unbound_frame_is_refused(variant_cuda_ad_rgb):
    with pytest.raises(RuntimeError, match='explicit transform'):
        mi.load_dict({'type': 'blender_transform', 'channel': 'View Vector'})
    with pytest.raises(RuntimeError, match='vector input'):
        _load('POINT')
    with pytest.raises(RuntimeError, match='shading point'):
        _load('Camera', vector=1.)
    with pytest.raises(RuntimeError, match='unknown channel'):
        _load('Window')
