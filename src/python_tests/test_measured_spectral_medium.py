"""Analytic and CUDA transport checks for measured spectral coefficients."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest

from mitsuba.python.spectral_volume import measured_scattering_medium


_WAVELENGTHS = (420., 505., 618., 704.)
_SCATTERING = (0., .65, 0., .18)
_EXTINCTION = (0., .65, .9, .35)


def test_measured_coefficients_interpolate_before_albedo(variant_cuda_ad_spectral):
    medium = mi.load_dict(measured_scattering_medium(
        _WAVELENGTHS, _SCATTERING, _EXTINCTION, g=.25))
    assert medium.is_homogeneous() and medium.has_spectral_extinction()
    mi_it = dr.zeros(mi.MediumInteraction3f)
    mi_it.wavelengths = mi.Spectrum(*_WAVELENGTHS)
    scatter, null, extinction = medium.get_scattering_coefficients(mi_it)
    dr.assert_allclose(scatter, mi.Spectrum(*_SCATTERING), atol=1e-6)
    dr.assert_allclose(null, 0., atol=1e-7)
    dr.assert_allclose(extinction, mi.Spectrum(*_EXTINCTION), atol=1e-6)

    mi_it.wavelengths = mi.Spectrum(462.5, 561.5, 661., 750.)
    scatter, null, extinction = medium.get_scattering_coefficients(mi_it)
    dr.assert_allclose(scatter, mi.Spectrum(.325, .325, .09, 0.), atol=1e-6)
    dr.assert_allclose(extinction, mi.Spectrum(.325, .775, .625, 0.), atol=1e-6)
    dr.assert_allclose(medium.get_majorant(mi_it), extinction, atol=1e-6)


def test_measured_clear_and_absorption_only(variant_cuda_ad_spectral):
    assert measured_scattering_medium(_WAVELENGTHS, [0.] * 4, [0.] * 4) is None
    params = measured_scattering_medium(_WAVELENGTHS, [0.] * 4, _EXTINCTION, g=.25)
    assert params['albedo'] == 0. and 'phase' not in params
    medium = mi.load_dict(params)
    mi_it = dr.zeros(mi.MediumInteraction3f)
    mi_it.wavelengths = mi.Spectrum(*_WAVELENGTHS)
    scatter, _, extinction = medium.get_scattering_coefficients(mi_it)
    dr.assert_allclose(scatter, 0., atol=1e-7)
    dr.assert_allclose(extinction, mi.Spectrum(*_EXTINCTION), atol=1e-6)


@pytest.mark.parametrize('wavelengths,scatter,extinction,g,error', [
    ((400., 400.000001), (0., .3), (.3, .3), 0., 'increasing'),
    ((400., 500.), (0., .2), (.3, .3), .999999999, 'constant'),
    ((400., 400.), (0., .3), (.3, .3), 0., 'increasing'),
    ((400., 500.), (0., .4), (.3, .3), 0., 'sigma_s'),
    ((400., 500.), (0., 0.), (.3, float('inf')), 0., 'sigma_t'),
    ((400., 500.), (0., .2), (.3, .3), 1., 'constant'),
    ((400., 500.), (.2,), (.3, .3), 0., 'share'),
])
def test_measured_medium_parameter_errors(wavelengths, scatter, extinction, g, error):
    with pytest.raises(ValueError, match=error):
        measured_scattering_medium(wavelengths, scatter, extinction, g)


def test_colored_measured_sphere_matches_monochromatic_transport(variant_cuda_ad_spectral):
    scene = mi.load_dict({
        'type': 'scene',
        'integrator': {'type': 'volpathmis', 'max_depth': 48},
        'sample': {'type': 'sphere', 'bsdf': {'type': 'null'},
                   'interior': measured_scattering_medium(
                       _WAVELENGTHS, _SCATTERING, _EXTINCTION, g=.25)},
        'illumination': {'type': 'constant',
                         'radiance': {'type': 'uniform', 'value': 1.}},
    })
    count = 2**16
    ray = mi.Ray3f(mi.Point3f(0., 0., dr.full(mi.Float, 3., count)),
                   mi.Vector3f(0., 0., -1.))

    def estimate(wavelengths, seed):
        ray.wavelengths = mi.Spectrum(*wavelengths)
        sampler = mi.load_dict({'type': 'independent'})
        sampler.seed(seed, count)
        value, _ = scene.integrator().sample(scene, sampler, ray)
        assert dr.all(dr.isfinite(value), axis=None)
        return np.array(dr.mean(value, axis=1)).reshape(-1)

    for seed in (12731, 71923):
        packet = estimate(_WAVELENGTHS, seed)
        mono = estimate((_WAVELENGTHS[3],) * 4, seed + 1)
        print(f'seed={seed} packet={packet.tolist()} mixed_hero={mono.tolist()}')
        np.testing.assert_allclose(packet[:3], [1., 1., np.exp(-1.8)], atol=.015, rtol=0.)
        np.testing.assert_allclose(packet[3], mono, atol=.015, rtol=0.)
        assert np.exp(-.7) < packet[3] < 1.
