"""Ray attributes on both sides of a sampled visibility boundary."""

import drjit as dr
import pytest

import mitsuba as mi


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


def _check_camera_transmittance():
    """A visible boundary is attenuated by the pane between it and the lens."""
    class UnitContrast:
        @staticmethod
        def sample_radiance_difference(scene, ss, depth, sampler, wavelengths, active):
            return dr.select(active, mi.Spectrum(1), 0), active

    camera = {"type": "perspective"}
    tint = 0.5
    if mi.is_spectral:
        camera["srf"] = {
            "type": "uniform", "value": 1, "wavelength_min": 400, "wavelength_max": 700,
        }
        tint = {
            "type": "regular", "wavelength_min": 400, "wavelength_max": 700,
            "values": "0.2,0.8",
        }
    sensor = mi.load_dict(camera)
    scene = mi.load_dict({
        "type": "scene",
        "pane": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 0, 1]),
            "bsdf": {
                "type": "thindielectric",
                "int_ior": 1.5,
                "ext_ior": 1.0,
                "specular_transmittance": tint,
            },
        },
    })
    ss = mi.SilhouetteSample3f()
    ss.time, ss.offset = 0, 0.001
    ss.p, ss.d, ss.n = [0, 0, 2], [0, 0, 1], [0, 1, 0]
    sampler = mi.load_dict({"type": "independent"})
    sampler.seed(7, 1 if mi.is_scalar else 4)
    detail = mi.ad.ProjectiveDetail(UnitContrast())
    value, wl = detail.eval_primary_silhouette_radiance_difference(
        scene, sampler, ss, sensor, mi.Bool(True)
    )
    # Normal incidence gives r=0.04 and T=(1-r)/(1+r)=12/13.
    expected = 300 * (0.2 + 0.002 * (wl - 400)) if mi.is_spectral else 0.5
    assert dr.allclose(mi.unpolarized_spectrum(value), (12 / 13) * expected)


def test_primary_camera_transmittance_rgb(variants_vec_backends_once_rgb):
    _check_camera_transmittance()


def test_primary_camera_transmittance_spectral(variants_vec_backends_once_spectral):
    _check_camera_transmittance()


def test_inactive_indirect_sensor_connection(variants_vec_backends_once_rgb):
    """A failed camera connection carries zero importance and finite UVs."""
    sensor = mi.load_dict({"type": "perspective"})
    scene = mi.load_dict({
        "type": "scene",
        "rect": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([3, 0, 2]),
        },
    })
    ss = dr.zeros(mi.SilhouetteSample3f)
    ss.p, ss.d, ss.n = [0, 0, 4], [0, 0, 1], [0, 1, 0]
    sampler = mi.load_dict({"type": "independent"})
    sampler.seed(0, 4)
    integrator = mi.load_dict({"type": "prb_projective", "max_depth": 3})
    weight, uv, _, active = integrator.sample_importance(
        scene, sensor, ss, 3, sampler, dr.zeros(mi.Ray3f).wavelengths, mi.Bool(True)
    )
    assert not dr.any(active)
    assert dr.allclose(weight, 0)
    assert dr.all(dr.isfinite(uv), axis=None)


@pytest.mark.parametrize("integrator", ["direct_projective", "prb_projective"])
def test_timed_indirect_sensor_connection(variants_vec_backends_once_rgb, integrator):
    """A Lambertian plane connects to an open row, and skips a closed row."""
    sensor = mi.load_dict({
        "type": "perspective",
        "shutter_open": 0,
        "shutter_close": 1,
        "rolling_shutter_type": "top",
        "rolling_shutter_duration": 0.25,
    })
    scene = mi.load_dict({
        "type": "scene",
        "plane": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 0, 2]).rotate([0, 1, 0], 180),
            "bsdf": {"type": "diffuse", "reflectance": 1.0},
        },
    })
    ss = dr.zeros(mi.SilhouetteSample3f)
    ss.p, ss.d, ss.n = [0, 0, 1], [0, 0, -1], [0, 1, 0]
    ss.time = mi.Float([0.5, 0.95])
    sampler = mi.load_dict({"type": "independent"})
    sampler.seed(0, 2)
    integrator = mi.load_dict({"type": integrator, "max_depth": 2})
    weight, uv, _, active = integrator.sample_importance(
        scene, sensor, ss, 2, sampler, dr.zeros(mi.Ray3f).wavelengths, mi.Bool(True)
    )

    it = dr.zeros(mi.Interaction3f)
    it.p, it.time = [0, 0, 2], ss.time
    _, response = sensor.sample_direction(it, mi.Point2f(0))
    assert dr.all(active == mi.Bool([True, False]))
    assert dr.allclose(weight, response / dr.pi)
    assert dr.all(dr.isfinite(uv), axis=None)
