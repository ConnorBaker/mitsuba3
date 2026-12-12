"""Ray attributes on both sides of a sampled visibility boundary."""

import drjit as dr
import mitsuba as mi
import pytest


@pytest.mark.parametrize("integrator", ["direct_projective", "prb_projective"])
def test_projective_foreground_spectrum(variants_vec_backends_once_spectral,
                                         integrator):
    """The foreground emission must be evaluated at the sampled wavelengths."""
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": integrator, "max_depth": 2},
        "light": {
            "type": "rectangle",
            "emitter": {
                "type": "area",
                "radiance": {
                    "type": "regular",
                    "wavelength_min": 400,
                    "wavelength_max": 700,
                    "values": "1, 4",
                },
            },
        },
    })
    # Use a real point on the light. The background ray starts just behind
    # its surface and sees black. The foreground ray sees the spectral ramp.
    ray = mi.Ray3f([0.1, 0.2, 1], [0, 0, -1])
    pi = scene.ray_intersect_preliminary(ray)
    assert dr.all(pi.is_valid())
    ss = dr.zeros(mi.SilhouetteSample3f)
    ss.shape, ss.prim_index, ss.uv = pi.shape, pi.prim_index, pi.prim_uv
    ss.p, ss.d, ss.offset = ray(pi.t), ray.d, 0.01

    sampler = mi.load_dict({"type": "independent"})
    sampler.seed(0, 1)
    for wavelength in (500, 600):
        delta, active = scene.integrator().sample_radiance_difference(
            scene, ss, 1, sampler, mi.UnpolarizedSpectrum(wavelength),
            mi.Bool(True))
        assert dr.all(active)
        assert dr.allclose(mi.unpolarized_spectrum(delta),
                           1 + (wavelength - 400) / 100)


def test_silhouette_time(variants_all_backends_once):
    ss = dr.zeros(mi.SilhouetteSample3f)
    ss.time = 0.625
    ss.d = mi.Vector3f(0, 0, 1)
    assert dr.allclose(ss.spawn_ray().time, 0.625)
