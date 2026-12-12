"""Time sampling, exposure densities and animated endpoint consistency."""

import drjit as dr
import mitsuba as mi
import pytest


def camera(kind="perspective", **props):
    T = mi.ScalarAffineTransform4f
    if kind == "thinlens":
        props.update(aperture_radius=0.02, focus_distance=2.)
    return mi.load_dict({
        "type": kind,
        "shutter_open": -1.,
        "shutter_close": 1.,
        "to_world": mi.AnimatedTransform4f({
            -1.: T().translate([-1, 0, 0]),
             1.: T().translate([1, 0, 0]),
        }),
        "film": {
            "type": "hdrfilm", "width": 8, "height": 8,
            "crop_offset_x": 2, "crop_width": 4,
            "crop_offset_y": 2, "crop_height": 4,
        },
        **props,
    })


@pytest.mark.parametrize("kind", ["perspective", "thinlens", "orthographic"])
def test_shutter_curve(variants_all_backends_once, kind):
    # Nonuniform inverse CDF: the two intervals carry equal probability.
    table = "0.125, 0.25, 0.875"
    global_sensor = camera(kind, shutter_table=table)
    pos = [0.5, 0.1]
    for time, expected, weight in [(-0.5, -0.625, 4.), (0.5, 0.125, 0.8)]:
        ray, _ = global_sensor.sample_ray(time, 0.5, pos, [0.5, 0.5])
        assert dr.allclose(ray.time, expected)
        assert dr.allclose(ray.o.x, expected, atol=1e-6)
        assert dr.allclose(global_sensor.eval_rolling_shutter_weight(ray.time, pos),
                           weight)
    assert dr.allclose(global_sensor.eval_rolling_shutter_weight(-0.8, pos), 0.)
    assert dr.allclose(global_sensor.eval_rolling_shutter_weight(0.9, pos), 0.)

    sensor = camera(kind, shutter_table=table, rolling_shutter_type="top",
                    rolling_shutter_duration=0.5, rolling_shutter_discrete=True)
    # Row 2 of 8 scans at 3/8. The requested quartile maps to 3/16.
    ray, _ = sensor.sample_ray(-0.5, 0.5, pos, [0.5, 0.5])
    assert dr.allclose(ray.time, -0.4375)
    assert dr.allclose(ray.o.x, ray.time, atol=1e-6)
    assert dr.allclose(sensor.eval_rolling_shutter_weight(ray.time, pos), 8.)
    assert dr.allclose(sensor.eval_rolling_shutter_weight(0.5, pos), 0.)

    if kind != "orthographic":
        # A matching connection in the opposite direction carries the
        # exposure density relative to a uniform sample of the whole shutter.
        it = dr.zeros(mi.Interaction3f)
        it.p, it.time = ray(2.), ray.time
        ds, weight = sensor.sample_direction(it, [0.5, 0.5])
        _, reference = camera(kind).sample_direction(it, [0.5, 0.5])
        assert dr.allclose(ds.time, ray.time)
        assert dr.allclose(ds.uv, [2., 0.4], atol=1e-5)
        assert dr.all(ds.pdf > 0)
        assert dr.any(reference > 0)
        assert dr.allclose(weight, 8 * reference)


@pytest.mark.parametrize("edge,expected", [
    ("top", 3 / 8), ("bottom", 6 / 8), ("left", 5 / 8), ("right", 4 / 8),
])
def test_shutter_discrete(variants_all_backends_once, edge, expected):
    sensor = camera(rolling_shutter_type=edge, rolling_shutter_discrete=True)
    for pos in ([0.51, 0.01], [0.74, 0.24]):
        time = sensor.sample_rolling_shutter_time(0., pos)
        assert dr.allclose(time, 2 * expected - 1)
        assert dr.allclose(sensor.eval_rolling_shutter_weight(time, pos), 0.)


@pytest.mark.parametrize("discrete", [False, True])
def test_shutter_border(variants_all_backends_once, discrete):
    sensor = camera(rolling_shutter_type="top", rolling_shutter_discrete=discrete)
    assert dr.allclose(sensor.sample_rolling_shutter_time(0., [0., -1.]),
                       -0.75 if discrete else -1.)
    assert dr.allclose(sensor.sample_rolling_shutter_time(0., [0., 2.]), 1.)


def test_shutter_table_boundaries(variants_all_backends_once):
    # The curve can contain repeated quantiles. Point masses have no
    # continuous density. The last table entry must never overrun a gather.
    sensor = camera(shutter_table="0.25,0.25")
    for time in (-1., 0., 1.):
        assert dr.allclose(sensor.sample_rolling_shutter_time(time, [0., 0.]),
                           -0.5)
    assert dr.allclose(sensor.eval_rolling_shutter_weight(-0.5, [0., 0.]), 0.)
    sensor = camera(shutter_table="0.125,0.875")
    assert dr.allclose(sensor.sample_rolling_shutter_time(1., [0., 0.]), 0.75)
    assert dr.allclose(sensor.eval_rolling_shutter_weight(0.75, [0., 0.]), 4 / 3)
    params = mi.traverse(sensor)
    params["rolling_shutter_duration"] = -0.1
    with pytest.raises(RuntimeError, match="rolling_shutter_duration"):
        params.update()


@pytest.mark.parametrize("table", ["0.5", "0.2,0.1", "-1,0", "0,1.1",
                                   "0,nan", "0,bad"])
def test_shutter_curve_validation(variants_all_backends_once, table):
    with pytest.raises(RuntimeError, match="shutter_table"):
        camera(shutter_table=table)


def test_shutter_moving_instance_and_light(variant_cuda_ad_rgb):
    """A camera ray, OptiX hit, light connection and both spawned rays agree."""
    T = mi.ScalarAffineTransform4f
    scene = mi.load_dict({
        "type": "scene",
        "group": {
            "type": "shapegroup",
            "receiver": {"type": "rectangle", "to_world": T().scale([10, 10, 1])},
        },
        "instance": {
            "type": "instance",
            "group": {"type": "ref", "id": "group"},
            "to_world": mi.AnimatedTransform4f({
                -1.: T().translate([0, 0, 2]),
                 1.: T().translate([0, 0, 4]),
            }),
        },
        "light": {
            "type": "point",
            "to_world": mi.AnimatedTransform4f({
                -1.: T().translate([-1, 2, 1]),
                 1.: T().translate([1, 2, 1]),
            }),
        },
    })
    sensor = camera("orthographic", rolling_shutter_type="top")
    ray, _ = sensor.sample_ray(0., 0.5, mi.Point2f(0.5, [0.1, 0.8]), [0.5, 0.5])
    assert dr.allclose(ray.time, [-0.4, 0.3])
    assert dr.allclose(ray.o.x, ray.time)
    si = scene.ray_intersect(ray)
    assert dr.all(si.is_valid())
    assert dr.allclose(si.time, ray.time)
    assert dr.allclose(si.p.z, 3 + ray.time)
    ds, _ = scene.emitters()[0].sample_direction(si, [0.5, 0.5])
    assert dr.allclose(ds.p.x, ray.time)
    assert dr.allclose(ds.time, ray.time)
    assert dr.allclose(si.spawn_ray(ds.d).time, ray.time)
    assert dr.allclose(si.spawn_ray_to(ds.p).time, ray.time)


def test_shutter_scanline_render(variant_cuda_ad_rgb):
    """Check the actual integrator path against an analytic occlusion edge."""
    import numpy as np

    T = mi.ScalarAffineTransform4f
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 1},
        "sensor": {
            "type": "orthographic",
            "shutter_open": 0., "shutter_close": 1.,
            "rolling_shutter_type": "top", "rolling_shutter_discrete": True,
            "jitter": False,
            "film": {
                "type": "hdrfilm", "width": 8, "height": 8,
                "rfilter": {"type": "box"},
            },
        },
        "environment": {"type": "constant"},
        "group": {"type": "shapegroup", "blocker": {"type": "rectangle"}},
        "instance": {
            "type": "instance",
            "group": {"type": "ref", "id": "group"},
            "to_world": mi.AnimatedTransform4f({
                0.: T().translate([1.03, 0, 2]),
                1.: T().translate([0.03, 0, 2]),
            }),
        },
    })
    # Opaque rectangle x range [0.03 - t, 2.03 - t]. The small offset
    # avoids exact edge hits, and the orthographic film sees x from +1 to -1.
    x = 1 - 2 * (np.arange(8) + 0.5) / 8
    t = (np.arange(8)[:, None] + 1) / 8
    image = np.array(mi.render(scene, spp=1, seed=41))
    assert np.allclose(image[:, :, 0], (x < 0.03 - t).astype(float))


def test_shutter_batch(variants_all_backends_once):
    child = {"type": "orthographic", "rolling_shutter_discrete": True,
             "shutter_open": -1., "shutter_close": 1.}
    spec = {
        "type": "batch",
        "shutter_open": -1., "shutter_close": 1.,
        "film": {"type": "hdrfilm", "width": 16, "height": 8},
        "sensor_0": dict(child, rolling_shutter_type="left"),
        "sensor_1": dict(child, rolling_shutter_type="right"),
    }
    batch = mi.load_dict(spec)
    # Local x=0.3 on both children selects column 2 of 8.
    for x, expected in [(0.15, -0.25), (0.65, 0.5)]:
        ray, _ = batch.sample_ray(0., 0.5, [x, 0.5], [0.5, 0.5])
        assert dr.allclose(ray.time, expected)

    with pytest.raises(RuntimeError, match="batch shutter interval"):
        mi.load_dict(dict(spec, shutter_open=0.))
    with pytest.raises(RuntimeError, match="child cameras"):
        mi.load_dict(dict(spec, shutter_table="0,1"))


@pytest.mark.parametrize("kind", ["perspective", "thinlens"])
def test_shutter_shifted_connections(variants_all_backends_once, kind):
    spec = {
        "type": kind, "near_clip": 0.25, "far_clip": 5.,
        "principal_point_offset_x": 0.25,
        "shutter_open": 0., "shutter_close": 1.,
        "rolling_shutter_type": "top", "rolling_shutter_duration": 0.5,
        "film": {
            "type": "hdrfilm", "width": 32, "height": 16,
            "crop_offset_x": 4, "crop_width": 16,
            "crop_offset_y": 2, "crop_height": 8,
        },
    }
    if kind == "thinlens":
        spec.update(aperture_radius=0.02, focus_distance=8.)
    sensor = mi.load_dict(spec)
    # A point inside the shifted crop and outside the unshifted crop.
    ray, _ = sensor.sample_ray(0.5, 0.5, [0.9375, 0.375], [0.5, 0.5])
    it = dr.zeros(mi.Interaction3f)
    it.time, it.p = ray.time, ray(2.)
    ds, weight = sensor.sample_direction(it, [0.5, 0.5])
    assert dr.allclose(ds.uv, [15, 3])
    assert dr.all(ds.pdf > 0)
    assert dr.any(weight > 0, axis=None)
    # A reference point beyond the far plane must not contribute even
    # when its projected image position falls inside the crop.
    it.p = ray(10.)
    ds, weight = sensor.sample_direction(it, [0.5, 0.5])
    assert dr.allclose(ds.pdf, 0.)
    assert dr.allclose(weight, 0.)


@pytest.mark.parametrize("kind", ["perspective", "thinlens"])
def test_shutter_projection_motion(variants_all_backends_once, kind):
    """Interpolation of projected coordinates agrees with a static lens."""
    import math

    spec = {
        "type": kind, "fov": 50, "fov_axis": "y", "pixel_aspect_ratio": 1.3,
        "near_clip": 0.25, "far_clip": 10., "principal_point_offset_x": 0.1,
        "shutter_open": -2., "shutter_close": 2.,
        "film": {"type": "hdrfilm", "width": 32, "height": 16},
    }
    if kind == "thinlens":
        spec.update(aperture_radius=0.1, focus_distance=3.)
    zoom = {"projection_scale_open": 1.5, "projection_scale_close": 0.4}
    sensor = mi.load_dict({**spec, **zoom})
    pos, pupil = [0.375, 0.625], [0.7, 0.8]
    for time, scale in [(-2., 1.5), (-1., 1.25), (0., 1.), (1., 0.7), (2., 0.4)]:
        fov = math.degrees(2 * math.atan(scale * math.tan(math.radians(25))))
        reference = mi.load_dict(dict(spec, fov=fov))
        a, _ = sensor.sample_ray(time, 0.5, pos, pupil)
        b, _ = reference.sample_ray(time, 0.5, pos, pupil)
        assert dr.allclose(a.o, b.o, atol=1e-6)
        assert dr.allclose(a.d, b.d, atol=1e-6)
        assert dr.allclose(a.cone.spread, b.cone.spread)
        it = dr.zeros(mi.Interaction3f)
        it.p, it.time = a(2.), a.time
        ds, weight = sensor.sample_direction(it, pupil)
        _, expected = reference.sample_direction(it, pupil)
        assert dr.allclose(ds.uv, [12., 10.])
        assert dr.any(weight > 0, axis=None)
        assert dr.allclose(weight, expected)

    # Remap the ray time before evaluating zoom.
    rolling = mi.load_dict({**spec, **zoom, "rolling_shutter_type": "top"})
    ray, _ = rolling.sample_ray(-2., 0.5, pos, pupil)
    ref, _ = sensor.sample_ray(0.5, 0.5, pos, pupil)
    assert dr.allclose(ray.time, 0.5)
    assert dr.allclose(ray.d, ref.d)

    with pytest.raises(RuntimeError, match="projection_scale"):
        mi.load_dict(dict(spec, projection_scale_close=0.))
