"""Check smooth, mirrored and unbounded window coordinates in CUDA."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _coordinate(channel, **args):
    return mi.load_dict({'type': 'blender_surface_coordinate', 'channel': channel,
                         'transform': mi.ScalarTransform4f(), **args})


@pytest.mark.parametrize('perspective', [True, False])
def test_surface_window_projection(variant_cuda_ad_rgb, perspective):
    field = _coordinate('Window', perspective=perspective, scale_x=.5, scale_y=2.,
                        center_x=.45, center_y=.8)
    si = dr.zeros(mi.SurfaceInteraction3f, 3)
    si.p = mi.Point3f(3., 1., mi.Float([1., -2., 0.]))
    expected = ([[1.95, -.3, 0.], [2.8, -.2, 0.], [0.] * 3] if perspective else
                [[1.95] * 3, [2.8] * 3, [0.] * 3])
    np.testing.assert_allclose(np.array(field.eval_3(si, True)), expected, atol=1.e-6)
    np.testing.assert_allclose(np.array(field.eval_1(si, True)), np.mean(expected, axis=0), atol=1.e-6)


@pytest.mark.parametrize('channel', ['Normal', 'Reflection'])
def test_surface_automatic_bump(variant_cuda_ad_rgb, channel):
    field = _coordinate(channel, bump_reference={'type': 'rgb', 'value': [.8, .5, .9]})
    si = dr.zeros(mi.SurfaceInteraction3f, 2)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0., 0., mi.Float([1., -1.]))
    v = np.array([.6, 0., .8] if channel == 'Normal' else [.96, 0., .28])
    expected = np.stack((v, -v), axis=1)
    np.testing.assert_allclose(np.array(field.eval_3(si, True)), expected, atol=1.e-6)
    np.testing.assert_allclose(np.array(field.eval_1(si, True)), expected.mean(axis=0), atol=1.e-6)


def test_surface_coordinate_requires_frame(variant_cuda_ad_rgb):
    with pytest.raises(RuntimeError, match='explicit frame'):
        mi.load_dict({'type': 'blender_surface_coordinate', 'channel': 'Reflection'})
