"""Sampling weights and physical channel responses in spectral variants."""

import drjit as dr
import pytest

import mitsuba as mi


def ramp(values, irregular=False):
    if irregular:
        return {"type": "irregular", "wavelengths": "400,700", "values": values}
    return {
        "type": "regular",
        "wavelength_min": 400,
        "wavelength_max": 700,
        "values": values,
    }


@pytest.mark.parametrize("irregular", [False, True])
def test_inverse_density(variants_all_spectral, irregular):
    """A normalized ramp and a scaled version must give the same weights."""
    ref = None
    for values in ("1,3", "2,6"):
        sensor = mi.load_dict({
            "type": "perspective",
            "srf": ramp(values, irregular),
        })
        wl, weight = sensor.sample_wavelengths(dr.zeros(mi.SurfaceInteraction3f), 0.125)
        weight = mi.unpolarized_spectrum(weight)
        # Integral of 1 + (lambda-400)/150 over [400, 700] equals 600.
        density = (1 + (wl - 400) / 150) / 600
        assert dr.allclose(weight * density, 1)
        if ref is not None:
            assert dr.allclose(wl, ref[0])
            assert dr.allclose(weight, ref[1])
        ref = wl, weight


def test_srf_mask_and_zero_density(variants_vec_backends_once_spectral):
    """A uniform Field reports a density even for inactive input lanes."""
    sensor = mi.load_dict({
        "type": "perspective",
        "srf": {"type": "uniform", "value": 2},
    })
    active = mi.Bool([True, False, True])
    _, weight = sensor.sample_wavelengths(
        dr.zeros(mi.SurfaceInteraction3f), mi.Float([0.1, 0.5, 0.8]), active
    )
    weight = mi.unpolarized_spectrum(weight)
    assert dr.allclose(weight, dr.select(active, mi.MI_CIE_MAX - mi.MI_CIE_MIN, 0.0))

    sensor = mi.load_dict({"type": "perspective", "srf": ramp("0,2")})
    wl, weight = sensor.sample_wavelengths(dr.zeros(mi.SurfaceInteraction3f), 0.0)
    weight = mi.unpolarized_spectrum(weight)
    assert dr.allclose(wl[0], 400)
    assert dr.allclose(weight[0], 0)
    assert dr.all(dr.isfinite(weight), axis=None)


def test_specfilm_response_once(variants_all_spectral):
    """Opposing channel ramps produce a uniform proposal and a known total."""
    sensor = mi.load_dict({
        "type": "perspective",
        "film": {
            "type": "specfilm",
            "srf_a": ramp("1,3"),
            "srf_b": ramp("3,1"),
        },
    })
    film = sensor.film()
    for u in (0.02, 0.58):
        wl, weight = sensor.sample_wavelengths(dr.zeros(mi.SurfaceInteraction3f), u)
        weight = mi.unpolarized_spectrum(weight)
        assert dr.allclose(weight, 300)
        channels = film.prepare_sample(weight, wl)
        a = channels[film.channels().index("srf_a")]
        b = channels[film.channels().index("srf_b")]
        assert dr.allclose(a, 300 * dr.mean(1 + (wl - 400) / 150, axis=0))
        assert dr.allclose(a + b, 1200)


@pytest.mark.parametrize("mode", ["regular", "irregular", "specfilm"])
def test_near_uniform_srf(variants_all_spectral, mode):
    """An adjacent float32 endpoint must not collapse a band onto its edges."""
    band = ramp("1,1.0000001192092896", mode == "irregular")
    settings = ({"film": {"type": "specfilm", "srf_a": band}}
                if mode == "specfilm" else {"srf": band})
    sensor = mi.load_dict({"type": "perspective", **settings})
    wl, weight = sensor.sample_wavelengths(dr.zeros(mi.SurfaceInteraction3f), .125)
    assert dr.allclose(wl[0], 437.5, atol=2.e-4, rtol=0.)
    assert dr.allclose(mi.unpolarized_spectrum(weight), 300., rtol=3.e-6)
