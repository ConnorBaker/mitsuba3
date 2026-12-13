"""CUDA procedural field tests using Blender 5.3.1 SVM point evaluations."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _points():
    si = dr.zeros(mi.SurfaceInteraction3f, 6)
    si.p = mi.Point3f([-.875, .01953125, 3.1875, -8.328125, .625, .125],
                      [-.125, .25, .515625, 12.25, .7, .015625],
                      [.25, .125, -2.1875, -.875, 1., -.25])
    return si


def _field(plugin, **params):
    return mi.load_dict({'type': plugin, **params,
                         'vector': {'type': 'blender_geometry', 'channel': 'Position'}})


@pytest.mark.parametrize('mode, expected', [
    (dict(wave_type='BANDS', bands_direction='DIAGONAL', wave_profile='SAW'),
     [.781784773, .969543219, .0920228958, .35687542, .346301556, .566059232]),
    (dict(wave_type='RINGS', rings_direction='SPHERICAL', wave_profile='TRI',
          distortion=1.125),
     [.116757393, .846756697, .781024933, .977096558, .894891739, .899757147]),
    (dict(wave_type='RINGS', rings_direction='X', wave_profile='SIN',
          distortion=1.125),
     [.868436217, .937518418, .910414338, .476414114, .614970088, .611487925]),
])
def test_wave(variant_cuda_ad_rgb, mode, expected):
    field = _field('blender_wave', channel='fac', scale=1.75, detail=2.25,
                   detail_scale=.875, detail_roughness=.375, phase_offset=-.8125, **mode)
    np.testing.assert_allclose(field.eval_1(_points(), True), expected, atol=2.e-5)
    assert field.is_spatially_varying()


def test_wave_edit(variant_cuda_ad_rgb):
    si = _points()
    field = _field('blender_wave', wave_type='RINGS', rings_direction='Y',
                   scale=1.75, detail=1., detail_scale=.875, detail_roughness=.375,
                   phase_offset=-.8125)
    params = mi.traverse(field)
    for name, value in [('detail', 2.25), ('distortion', 1.125)]:
        key, = [key for key in params.keys() if key.startswith(name + '.')]
        params[key] = value
    params.update()
    expected = [.106811345, .955892026, .936302125, .995010734, .996950746, .972989202]
    np.testing.assert_allclose(field.eval_1(si, True), expected, atol=2.e-5)


@pytest.mark.parametrize('depth, distortion, rgb', [
    (10, .875, [[.855042815, .290645242, .890951991],
                [.86807394, .254605472, .798057318],
                [.881591678, .224287868, .797868073]]),
    (2, -.875, [[.146916479, .428977877, .520734847],
                [.596985638, .886892855, .80950284],
                [.393765748, .981652975, .817531765]]),
    (0, 0., [[-.499690294, 1.49986243, .541469753],
             [-.125500083, -.290494919, 1.11900568],
             [.547860026, 1.49348068, 1.13506353]]),
])
def test_magic(variant_cuda_ad_rgb, depth, distortion, rgb):
    si = _points()
    opts = dict(scale=1.25, turbulence_depth=depth, distortion=distortion)
    color = _field('blender_magic', channel='color', **opts)
    fac = _field('blender_magic', channel='fac', **opts)
    np.testing.assert_allclose(np.asarray(color.eval_3(si, True)).T[:3], rgb, atol=2.e-5)
    np.testing.assert_allclose(np.asarray(fac.eval_1(si, True))[:3],
                               np.mean(rgb, axis=1), atol=2.e-5)


def test_brick(variant_cuda_ad_rgb):
    si = _points()
    opts = dict(scale=1., mortar_size=.03125, mortar_smooth=.625, offset=.375,
                offset_frequency=2, squash=1.25, squash_frequency=3)
    color = _field('blender_brick', channel='color', **opts, bias=-.1875,
                   color1=dict(type='rgb', value=[0., 1., 0.]),
                   color2=dict(type='rgb', value=[1., 0., 0.]),
                   mortar=dict(type='rgb', value=[0., 0., 1.]))
    fac = _field('blender_brick', channel='fac', **opts)
    f = np.array([0., 1., .896, 1., 0., .896])
    t = np.array([0., 0., 0., .541783035, .456330478, .075750649])
    expected = np.stack([t*(1-f), (1-t)*(1-f), f])
    np.testing.assert_allclose(fac.eval_1(si, True), f, atol=2.e-6)
    np.testing.assert_allclose(color.eval_3(si, True), expected, atol=2.e-6)


@pytest.mark.parametrize('plugin, opts, message', [
    ('blender_magic', dict(turbulence_depth=11), 'turbulence_depth'),
    ('blender_brick', dict(brick_width=0.), 'brick_width'),
    ('blender_wave', dict(wave_profile='INVALID'), 'wave_profile'),
    ('blender_wave', dict(detail=16., distortion=.2), 'detail'),
])
def test_bad_parameter(variant_cuda_ad_rgb, plugin, opts, message):
    with pytest.raises(RuntimeError, match=message):
        _field(plugin, **opts)


def test_unsupported_spectral(variant_cuda_ad_spectral):
    with pytest.raises(RuntimeError, match='JIT RGB'):
        _field('blender_wave')
