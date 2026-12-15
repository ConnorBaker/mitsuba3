"""Check spectral free-flight proposal support in the CUDA volpathmis integrator."""

import math

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


_WAVELENGTHS = (400., 500., 600., 700.)
_EXTINCTION = (.6, 1.2, 2.2, 3.4)


def _spectral_medium():
    return {'type': 'homogeneous', 'albedo': 0.,
            'sigma_t': {'type': 'constvolume', 'value': {
                'type': 'regular', 'wavelength_min': 400., 'wavelength_max': 700.,
                'values': ' '.join(map(str, _EXTINCTION)),
            }}}


def test_medium_honors_spectral_channel(variant_cuda_ad_spectral):
    medium = mi.load_dict(_spectral_medium())
    ray = mi.Ray3f(mi.Point3f(0.), mi.Vector3f(0., 0., 1.))
    ray.wavelengths = mi.Spectrum(*_WAVELENGTHS)
    channel = mi.UInt32([0, 1, 2, 3])
    u = .43
    interaction = medium.sample_interaction(ray, mi.Float(u), channel, True)
    expected = -math.log1p(-u) / np.array(_EXTINCTION)
    assert dr.all(interaction.is_valid())
    np.testing.assert_allclose(np.array(interaction.t), expected, rtol=2e-6)


def _probe(distance, medium, wavelengths):
    scale = mi.ScalarTransform4f.scale([2., 2., .5 * distance])
    slab = mi.ScalarTransform4f.translate([0., 0., -.5 * distance]) @ scale
    scene = mi.load_dict({
        'type': 'scene', 'integrator': {'type': 'volpathmis', 'max_depth': 8},
        'slab': {'type': 'cube', 'to_world': slab, 'bsdf': {'type': 'null'},
                 'interior': medium},
        'light': {'type': 'rectangle',
                  'to_world': mi.ScalarTransform4f.translate([0., 0., -distance - 1.]),
                  'emitter': {'type': 'area', 'radiance': {'type': 'uniform', 'value': 1.}}},
    })
    count = 2**16
    z = dr.full(mi.Float, 1., count)
    ray = mi.Ray3f(mi.Point3f(0., 0., z), mi.Vector3f(0., 0., -1.))
    if mi.is_spectral:
        ray.wavelengths = mi.Spectrum(*wavelengths)
    results = []
    for seed in (1223, 7661):
        sampler = mi.load_dict({'type': 'independent'})
        sampler.seed(seed, count)
        value, _ = scene.integrator().sample(scene, sampler, ray)
        assert dr.all(dr.isfinite(value), axis=None)
        results.append(np.array(dr.mean(value, axis=1)).reshape(-1).tolist())
    return np.array(results)


@pytest.mark.parametrize('distance', [.37, .74])
@pytest.mark.parametrize('hero', [False, True], ids=['distinct', 'hero'])
def test_volpathmis_matches_spectral_beer_lambert(variant_cuda_ad_spectral, distance, hero):
    wavelengths = (500.,) * 4 if hero else _WAVELENGTHS
    extinction = (_EXTINCTION[1],) * 4 if hero else _EXTINCTION
    actual = _probe(distance, _spectral_medium(), wavelengths)
    expected = np.exp(-distance * np.array(extinction))
    print(f'spectral distance={distance} hero={hero} expected={expected.tolist()} measured={actual.tolist()}')
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=.008, rtol=0.)


def test_volpathmis_matches_rgb_beer_lambert(variant_cuda_ad_rgb):
    extinction = (.6, .4, .2)
    medium = {'type': 'homogeneous', 'albedo': 0.,
              'sigma_t': {'type': 'rgb', 'value': list(extinction)}}
    actual = _probe(.74, medium, ())
    expected = np.exp(-.74 * np.array(extinction))
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=.008, rtol=0.)
