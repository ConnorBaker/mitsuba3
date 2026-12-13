"""CUDA controls with a missing or nearly clear RGB collision channel."""

import math

import mitsuba as mi
import numpy as np
import pytest


METHODS = [
    pytest.param({'type': 'volpath'}, id='volpath'),
    pytest.param({'type': 'volpathmis'}, id='spectral-mis'),
    pytest.param({'type': 'volpathmis', 'use_spectral_mis': False}, id='no-spectral-mis'),
]


def _scene(method, sigma):
    return {
        'type': 'scene',
        'integrator': dict(method, rr_depth=32, max_depth=28),
        'sensor': {
            'type': 'orthographic',
            'to_world': mi.ScalarTransform4f().look_at(
                origin=[0., 0., 3.], target=[0., 0., 0.], up=[0., 1., 0.]).scale(.02),
            'film': {'type': 'hdrfilm', 'width': 24, 'height': 24, 'pixel_format': 'rgb',
                     'rfilter': {'type': 'box'}}},
        'world': {'type': 'constant', 'radiance': 1.},
        'box': {'type': 'cube', 'bsdf': {'type': 'null'}, 'interior': {
            'type': 'homogeneous', 'sigma_t': {'type': 'rgb', 'value': sigma},
            'albedo': 1.}}
    }


def _check(scene, expected):
    image = np.asarray(mi.render(mi.load_dict(scene), seed=18375, spp=256))
    assert np.isfinite(image).all()
    actual = image.mean(axis=(0, 1), dtype=np.float64)
    np.testing.assert_allclose(actual, expected, atol=.02, rtol=0.)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('sigma,nee', [
    ([0., .35, .6], True), ([.6, 0., 0.], True),
    ([.6, .001, .35], True), ([.35, .6, 0.], False)])
def test_conservation(variant_cuda_ad_rgb, method, sigma, nee):
    # Conservative scattering leaves isotropic illumination unchanged.
    # A clear sampling channel is allowed to escape but can never collide.
    scene = _scene(method, sigma)
    scene['box']['interior']['sample_emitters'] = nee
    _check(scene, np.ones(3))


@pytest.mark.parametrize('method', METHODS)
def test_unbounded(variant_cuda_ad_rgb, method):
    scene = _scene(method, [0., .35, .6])
    scene['sensor']['medium'] = scene.pop('box')['interior']
    scene['sensor']['medium']['albedo'] = 0.
    _check(scene, [1., 0., 0.])


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('shadow', [False, True])
def test_diffuse_and_shadow(variant_cuda_ad_rgb, method, shadow):
    sigma = [0., .35, .6]
    scene = _scene(method, sigma)
    color = [.61, .36 if shadow else 0., .92]
    scene['wall'] = {'type': 'rectangle',
                     'to_world': mi.ScalarTransform4f().translate([0., 0., -2.]),
                     'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': color}}}
    if shadow:
        # Both the camera ray and the light connection traverse the slab.
        # At this magnification the off-axis correction is below 0.0001.
        del scene['world']
        scene['box']['interior']['albedo'] = 0.
        scene['lamp'] = {'type': 'point', 'position': [0., 0., 2.5],
                         'intensity': math.pi * 4.5 ** 2}
        _check(scene, np.asarray(color) * np.exp(-4. * np.asarray(sigma)))
    else:
        del scene['box']
        _check(scene, color)
