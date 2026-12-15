"""Beer–Lambert controls of the homogeneous OpenPBR spectral interior."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest

from mitsuba.python.openpbr_volume import spectral_absorption_medium, transmission_medium


def _regular(values):
    return {'type': 'regular', 'wavelength_min': 400., 'wavelength_max': 700.,
            'values': values}


@pytest.mark.parametrize('depth', [.37, .74])
@pytest.mark.parametrize('kind', ['regular', 'irregular', 'rgb'])
def test_openpbr_spectral_absorption_coefficients(variant_cuda_ad_spectral, depth, kind):
    field = _regular('0.0 0.42 0.68 1.0')
    medium_interaction = dr.zeros(mi.MediumInteraction3f)
    medium_interaction.wavelengths = mi.Spectrum(400., 500., 600., 700.)
    expected_t = mi.Spectrum(.001, .42, .68, 1.)
    if kind == 'irregular':
        field = {'type': 'irregular', 'wavelengths': '400 515 637 700',
                 'values': '0.0 0.42 0.68 1.0'}
        medium_interaction.wavelengths = mi.Spectrum(400., 515., 637., 700.)
    if kind == 'rgb':
        field = (.2, .6, .85)
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.wavelengths = medium_interaction.wavelengths
        spectrum = mi.load_dict({'type': 'srgb', 'color': mi.ScalarColor3f(*field)})
        expected_t = dr.clip(spectrum.eval(si), .001, 1.)
    medium = mi.load_dict(spectral_absorption_medium(depth, field))
    assert medium.is_homogeneous() and medium.has_spectral_extinction()
    scatter, null, extinction = medium.get_scattering_coefficients(medium_interaction)
    dr.assert_allclose(scatter, 0., atol=1e-7)
    dr.assert_allclose(null, 0., atol=1e-7)
    dr.assert_allclose(extinction, -dr.log(expected_t) / depth, atol=2e-6, rtol=3e-5)
    dr.assert_allclose(dr.exp(-extinction * depth), expected_t, atol=2e-6)
    dr.assert_allclose(dr.exp(-extinction * (2 * depth)), dr.square(expected_t), atol=2e-6)


@pytest.mark.parametrize('distance', [.37, .74])
@pytest.mark.parametrize('integrator', [
    {'type': 'volpath'}, {'type': 'volpathmis', 'use_spectral_mis': False},
], ids=['volpath', 'spectral_mis_disabled'])
def test_fixed_wavelengths_through_openpbr_slab(variant_cuda_ad_spectral, distance, integrator):
    depth = .37
    slab = mi.ScalarTransform4f.translate([0., 0., -.5 * distance])
    slab = slab @ mi.ScalarTransform4f.scale([2., 2., .5 * distance])
    scene = mi.load_dict({
        'type': 'scene', 'integrator': {**integrator, 'max_depth': 8},
        'slab': {'type': 'cube', 'to_world': slab, 'bsdf': {'type': 'null'},
                 'interior': spectral_absorption_medium(depth, _regular('0.34 0.58 0.72 0.90'))},
        'light': {'type': 'rectangle',
                  'to_world': mi.ScalarTransform4f.translate([0., 0., -distance - 1.]),
                  'emitter': {'type': 'area', 'radiance': {'type': 'uniform', 'value': 1.}}},
    })
    rays = 2**16
    z = dr.full(mi.Float, 1., rays)
    ray = mi.Ray3f(mi.Point3f(0., 0., z), mi.Vector3f(0., 0., -1.))
    ray.wavelengths = mi.Spectrum(400., 500., 600., 700.)
    expected = np.array([.34, .58, .72, .90]) ** (distance / depth)
    values = []
    for seed in (1223, 7661):
        sampler = mi.load_dict({'type': 'independent'})
        sampler.seed(seed, rays)
        estimate, _ = scene.integrator().sample(scene, sampler, ray)
        assert dr.all(dr.isfinite(estimate), axis=None)
        mean = np.array(dr.mean(estimate, axis=1)).reshape(-1)
        np.testing.assert_allclose(mean, expected, rtol=0., atol=.008)
        values.append(mean.tolist())
    print(f'integrator={integrator} distance={distance} expected={expected.tolist()} measured={values}')


def test_spectral_absorption_scalar_and_invalid_inputs():
    assert spectral_absorption_medium(.37, 1.) is None
    assert spectral_absorption_medium(.37, (.4, .4, .4)) == transmission_medium(.37, (.4, .4, .4))
    assert spectral_absorption_medium(.37, .4) == transmission_medium(.37, (.4, .4, .4))
    with pytest.raises(ValueError, match='sampled spectrum'):
        spectral_absorption_medium(.37, {'type': 'bitmap'})
    with pytest.raises(ValueError, match='positive constant'):
        spectral_absorption_medium(0., (.4, .5, .6))
