"""Ray geometry, importance, exposure and lens boundaries of the panorama sensor."""

import math

import drjit as dr
import numpy as np
import pytest

import mitsuba as mi

MODELS = (
    "equirectangular", "central_cylindrical", "equiangular_cubemap_face",
    "mirrorball", "fisheye_equidistant", "fisheye_equisolid", "fisheye_lens_polynomial",
)


def _camera(model="equirectangular", **props):
    return mi.load_dict({
        "type": "panorama", "projection": model,
        "near_clip": 0.2, "far_clip": 8,
        "film": {"type": "hdrfilm", "width": 120, "height": 80},
        **props,
    })


def _sample(camera, u, v, time=0, aperture=(0.5, 0.5)):
    return camera.sample_ray(time, 0.3, [u, v], aperture)


def _connect(camera, p, time=0, sample=0.5):
    it = dr.zeros(mi.Interaction3f)
    it.p, it.time = p, time
    return camera.sample_direction(it, mi.Point2f(sample))


@pytest.mark.parametrize("model", MODELS)
def test_panorama_axis(variants_vec_backends_once_rgb, model):
    """Known horizontal ray at 3/4 width. Mitsuba's local +x points left."""
    extra = {}
    if model == "fisheye_lens_polynomial":
        extra = {f"fisheye_polynomial_k{i}": 0.0 for i in range(5)}
        extra["fisheye_polynomial_k1"] = -0.1
        extra["fisheye_polynomial_k2"] = -0.001
    sensor = _camera(model, **extra)
    angles = {
        "equirectangular": math.pi / 2,
        "central_cylindrical": math.pi / 2,
        "equiangular_cubemap_face": math.pi / 8,
        "mirrorball": math.pi / 3,
        "fisheye_equidistant": math.pi / 4,
        "fisheye_equisolid": 2 * math.asin(9 / 21),
        "fisheye_lens_polynomial": 0.1 * 9 + 0.001 * 81,
    }
    for u in (0.5, 0.75):
        theta = 0 if u == 0.5 else angles[model]
        ray, weight = _sample(sensor, u, 0.5)
        assert dr.allclose(ray.d, mi.Vector3f(-math.sin(theta), 0, math.cos(theta)), atol=2e-6)
        assert dr.allclose(weight, 1)
        assert dr.allclose(ray.o, 0.2 * ray.d)
        assert dr.allclose(ray.maxt, 7.8)
        assert not sensor.needs_aperture_sample()
        ds, response = _connect(sensor, ray.d * 2)
        assert dr.allclose(ds.uv, mi.Point2f(120 * u, 40), atol=2e-4)
        assert dr.allclose(ds.pdf, 1)
        assert dr.all(response > 0, axis=None)
    # Panorama clipping is radial, including rays that point behind +z.
    for distance in (0.1, 10.0):
        ds, weight = _connect(sensor, ray.d * distance)
        assert dr.allclose(weight, 0)
        assert dr.allclose(ds.pdf, 0)


@pytest.mark.parametrize("model", MODELS)
def test_panorama_shift_crop_and_importance(variants_vec_backends_once_rgb, model):
    """The angular area of a pixel fixes both cone spread and reverse weight."""
    props = {
        "shift_x": 0.043, "shift_y": -0.017, "pixel_aspect_ratio": 0.7,
        "to_world": mi.ScalarTransform4f().translate([0.2, -1, 0.6]).rotate([1, 0, 0], 37),
    }
    if model == "equirectangular":
        props.update(longitude_min=-2.1, longitude_max=2.85, latitude_min=-1, latitude_max=1.2)
    elif model == "central_cylindrical":
        props.update(central_cylindrical_range_u_min=-1.7, central_cylindrical_range_u_max=2,
                     central_cylindrical_range_v_min=-0.75, central_cylindrical_range_v_max=1.25,
                     central_cylindrical_radius=2)
    elif model in ("fisheye_equisolid", "fisheye_lens_polynomial"):
        props.update(sensor_width=30, sensor_height=16, sensor_fit="vertical")
    full = _camera(model, **props)
    crop = _camera(model, film={
        "type": "hdrfilm", "width": 120, "height": 80, "crop_offset_x": 30,
        "crop_offset_y": 20, "crop_width": 72, "crop_height": 40,
    }, **props)
    u, v = 0.48, 0.31
    raw, _ = _sample(full, (30 + u * 72) / 120, (20 + v * 40) / 80)
    ray, _ = _sample(crop, u, v)
    assert dr.allclose(ray.d, raw.d, atol=2e-6)
    assert dr.allclose(ray.o, raw.o, atol=2e-6)
    assert dr.allclose(ray.cone.spread, raw.cone.spread)
    ds, response = _connect(crop, ray(2.8))
    assert dr.allclose(ds.uv, mi.Point2f(u * 72, v * 40), atol=3e-4)
    assert dr.allclose(ds.d, -ray.d)
    assert dr.allclose(ds.dist, 3)

    def d(x, y):
        return _sample(crop, x, y)[0].d

    h = 0.001
    dx = (d(u + h, v) - d(u - h, v)) / (2 * h)
    dy = (d(u, v + h) - d(u, v - h)) / (2 * h)
    area = dr.norm(dr.cross(dx, dy))
    assert dr.allclose(response, 1 / (9 * area), rtol=1e-3)
    assert dr.allclose(ray.cone.spread, dr.sqrt(area / (72 * 40)), rtol=1e-3)
    assert dr.allclose(ray.cone.width, 0.2 * ray.cone.spread)
    outside, _ = _sample(full, 0.24, 0.5)
    invalid, _ = _connect(crop, outside(2))
    assert dr.allclose(invalid.pdf, 0)


def test_panorama_meridian_and_pole(variants_vec_backends_once_rgb):
    """Wrapping must account for shift. Folded samples have two raster positions."""
    sensor = _camera(shift_x=0.25)
    for x in (0.73, 0.77, 0.99):
        ray, _ = _sample(sensor, x, 0.3)
        ds, _ = _connect(sensor, ray(2))
        assert dr.allclose(ds.uv.x, x * 120, atol=1e-4)
    sensor = _camera(shift_y=0.2)
    a, _ = _sample(sensor, 0.25, 0.1)
    b, _ = _sample(sensor, 0.75, 0.3)
    assert dr.allclose(a.d, b.d, atol=2e-6)
    for x, y, s in ((0.25, 0.1, 0.25), (0.75, 0.3, 0.75)):
        ds, weight = _connect(sensor, a.d * 2, sample=s)
        assert dr.allclose(ds.uv, mi.Point2f(x * 120, y * 80), atol=1e-4)
        jacobian = 2 * math.pi**2 * math.cos(0.4 * math.pi)
        assert dr.allclose(weight, 2 / (4 * jacobian))
    for y in (0, 1, -1):
        ds, weight = _connect(sensor, mi.Point3f(0, y, 0))
        assert dr.allclose(ds.pdf, 0)
        assert dr.allclose(weight, 0)
        assert dr.all(dr.isfinite(ds.uv), axis=None)


@pytest.mark.parametrize("model", ["mirrorball", "fisheye_equidistant", "fisheye_equisolid"])
def test_panorama_spectral_mask(variants_vec_backends_once_spectral, model):
    sensor = _camera(model, srf={
        "type": "uniform", "value": 1.0, "wavelength_min": 400, "wavelength_max": 700,
    })
    pos = mi.Point2f(mi.Float([0.5, 0.01, 0.5]), mi.Float([0.5, 0.01, 0.5]))
    ray, weight = sensor.sample_ray(0, 0.2, pos, [0.5, 0.5], mi.Bool([True, True, False]))
    assert dr.allclose(mi.unpolarized_spectrum(weight), mi.Float([300, 0, 0]))
    assert dr.allclose(ray.maxt, mi.Float([7.8, 0, 0]))
    assert dr.all(dr.isfinite(ray.d), axis=None)
    assert dr.all(dr.isfinite(ray.cone.spread))


def test_panorama_timed_camera(variants_vec_backends_once_rgb):
    transform = mi.ScalarTransform4f
    sensor = _camera(
        shutter_open=0, shutter_close=1, shutter_table="0,0.25,1",
        rolling_shutter_type="top", rolling_shutter_duration=0.5,
        rolling_shutter_discrete=True,
        film={"type": "hdrfilm", "width": 8, "height": 8, "crop_width": 4,
              "crop_height": 4, "crop_offset_x": 2, "crop_offset_y": 2},
        to_world=mi.AnimatedTransform4f({
            0.0: transform(), 1.0: transform().translate([1, 0, 0])
        }),
    )
    ray, _ = _sample(sensor, 0.5, 0.12, time=0.25)
    expected = 0.5 * 0.125 + 0.5 * 3 / 8
    assert dr.allclose(ray.time, expected)
    assert dr.allclose(ray.o - ray.d * 0.2, mi.Vector3f(expected, 0, 0), atol=1e-6)
    ds, weight = _connect(sensor, ray(1.8), expected)
    assert dr.allclose(ds.uv, mi.Point2f(2, 0.48), atol=1e-5)
    assert dr.allclose(ds.time, expected)
    latitude = (0.5 - 2.48 / 8) * math.pi
    jacobian = 0.25 * 2 * math.pi**2 * math.cos(latitude)
    assert dr.allclose(weight, 4 / (4 * jacobian))


@pytest.mark.parametrize("model", ["equirectangular", "mirrorball", "fisheye_equidistant"])
def test_panorama_aperture(variants_vec_backends_once_rgb, model):
    sensor = _camera(model, focus_distance=3, aperture_radius=0.05, aperture_ratio=1.4,
                     aperture_blades=5, aperture_rotation=0.75)
    pinhole = _camera(model)
    assert sensor.needs_aperture_sample()
    for u, v in ((0.5, 0.5), (0.69, 0.32)):
        chief = _sample(pinhole, u, v)[0].d
        for aperture in ((0.1, 0.83), (0.76, 0.54)):
            ray, _ = _sample(sensor, u, v, aperture=aperture)
            origin = ray.o - ray.d * 0.2
            assert dr.all(dr.norm(origin) <= 0.05)
            assert dr.allclose(dr.dot(origin, chief), 0, atol=1e-6)
            assert dr.allclose(ray.d, dr.normalize(chief * 3 - origin), atol=2e-6)
    with pytest.raises(RuntimeError, match="pinhole"):
        _connect(sensor, mi.Point3f(0, 0, 1))


@pytest.mark.parametrize("model", ["equirectangular", "mirrorball"])
@pytest.mark.parametrize("blades", [0, 5])
def test_panorama_pupil_coordinates(variants_vec_backends_once_rgb, model, blades):
    """The same two variates select the same tangent-plane point as Cycles."""
    chief = _sample(_camera(model), 0.61, 0.29)[0].d
    sensor = _camera(model, focus_distance=3, aperture_radius=0.1, aperture_ratio=1.4,
                     aperture_blades=blades, aperture_rotation=0.37)
    if blades:
        sample = (0.45, 0.25)
        # Third sector, fraction 0.25. The adjacent vertex weights are
        # 1 - sqrt(0.25) and sqrt(0.25) * 0.25.
        angle = math.pi / blades
        rotation = 4 * angle + 0.37
        x, y = 0.625 * math.cos(angle), 0.375 * math.sin(angle)
        a = x * math.cos(rotation) - y * math.sin(rotation)
        b = x * math.sin(rotation) + y * math.cos(rotation)
    else:
        sample, a, b = (0.75, 0.5), 0.5, 0.0
    mirror = model == "mirrorball"
    axis = mi.Vector3f(-1, 0, 0) if mirror else mi.Vector3f(0, 0, 1)
    u = dr.normalize(axis - chief * dr.dot(axis, chief))
    v = dr.cross(u, chief) if mirror else dr.cross(chief, u)
    expected = 0.1 * (u * (a / 1.4) + v * b)
    ray, _ = _sample(sensor, 0.61, 0.29, aperture=sample)
    assert dr.allclose(ray.o - ray.d * 0.2, expected, atol=1e-6)


def test_panorama_polynomial_and_updates(variants_vec_backends_once_rgb):
    sensor = _camera("fisheye_lens_polynomial")
    ray, _ = _sample(sensor, 0.5, 0.5)
    assert dr.allclose(ray.d.y, 1.1735144e-5, atol=2e-7)
    ds, _ = _connect(sensor, ray(1))
    assert dr.allclose(ds.uv, mi.Point2f(60, 40), atol=2e-4)
    params = mi.traverse(sensor)
    params["fisheye_polynomial_k1"] = 0.1
    params.update()
    changed, _ = _sample(sensor, 0.55, 0.5)
    assert dr.all(changed.d.x > 0)
    with pytest.raises(RuntimeError, match="strictly increasing"):
        _connect(sensor, changed(2))
    params["pixel_aspect_ratio"] = 0.0
    with pytest.raises(RuntimeError, match="pixel_aspect_ratio"):
        params.update()


@pytest.mark.parametrize("model,extra", [
    ("unknown", {}), ("equirectangular", {"latitude_min": 2}),
    ("equirectangular", {"longitude_min": -3.5}),
    ("central_cylindrical", {"central_cylindrical_radius": 0}),
    ("fisheye_equidistant", {"fisheye_fov": math.tau + 0.1}),
    ("fisheye_equisolid", {"sensor_fit": "diagonal"}),
    ("fisheye_equisolid", {"fisheye_lens": 0}),
    ("mirrorball", {"aperture_radius": -1}),
    ("equiangular_cubemap_face", {"near_clip": 8}),
])
def test_panorama_reject_bad_parameters(variants_all_backends_once, model, extra):
    with pytest.raises(RuntimeError):
        _camera(model, **extra)


@pytest.mark.parametrize("model", ["mirrorball", "fisheye_equidistant"])
def test_panorama_lens_boundary_image(variant_cuda_ad_rgb, model):
    """The ordinary GPU sampling path zeros every pixel outside the lens."""
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 1},
        "environment": {"type": "constant", "radiance": 1},
        "sensor": {
            "type": "panorama", "projection": model, "jitter": False,
            "film": {"type": "hdrfilm", "width": 16, "height": 8,
                     "rfilter": {"type": "box"}},
        },
    })
    x = (np.arange(16) + 0.5) / 16 - 0.5
    y = (np.arange(8) + 0.5) / 8 - 0.5
    expected = x[None, :]**2 + y[:, None]**2 <= 0.25
    image = np.asarray(mi.render(scene, spp=1, seed=7))
    np.testing.assert_allclose(image, np.repeat(expected[:, :, None], 3, axis=2), atol=1e-5)
