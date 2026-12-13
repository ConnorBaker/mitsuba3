"""Ray minibatches keep source shutter intervals and full-film readout position."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _sensor(**kwargs):
    return mi.load_dict({
        "type": "perspective",
        "fov": 50.0,
        "film": {
            "type": "hdrfilm",
            "pixel_format": "rgb",
            "width": 4,
            "height": 2,
            "rfilter": {"type": "box"},
        },
        **kwargs,
    })


def _loader(sensors):
    return mi.ad.loaders.RayDataLoader(
        sensors,
        [dr.zeros(mi.TensorXf, shape=(2, 4, 3)) for _ in sensors],
        pixels_per_batch=8 * len(sensors),
        tile_size=1,
        seed=321,
    )


@pytest.mark.parametrize("spp", [1, 4])
def test_flat_sensor_shutters(variant_cuda_ad_rgb, spp):
    sensors = [
        _sensor(shutter_open=-2.0, shutter_close=-2.0),
        _sensor(shutter_open=1.5, shutter_close=3.0),
        _sensor(shutter_open=-0.2, shutter_close=0.2,
                rolling_shutter_type="top", rolling_shutter_duration=0.1),
        _sensor(shutter_open=8.0, shutter_close=10.0,
                rolling_shutter_type="right", rolling_shutter_discrete=True,
                rolling_shutter_duration=0.75, shutter_table="0, 0.25, 1"),
    ]
    loader = _loader(sensors)
    _, flat = loader.next()
    assert flat.shutter_open() == 0 and flat.shutter_open_time() == 1
    pixels = dr.repeat(flat.pixel_idx, spp)
    idx = dr.arange(mi.UInt32, dr.width(pixels))
    u = (mi.Float(idx % 4) + 0.5) / 4
    xy = mi.Point2f((mi.Float(idx // spp) + u) / loader.pixels_per_batch, 1.0 - u)
    ray, weight = flat.sample_ray(u, 0.5, xy, mi.Point2f(0.5))
    assert dr.all(weight > 0, axis=None)
    # Source position is independent of the shuffled minibatch index.
    sx = (mi.Float(pixels % 4) + u) / 4
    sy = (mi.Float((pixels % 8) // 4) + (1.0 - u)) / 2
    expected = np.empty(dr.width(pixels), dtype=np.float64)
    for i, sensor in enumerate(sensors):
        t = sensor.shutter_open() + u * sensor.shutter_open_time()
        direct, _ = sensor.sample_ray(t, 0.5, mi.Point2f(sx, sy), mi.Point2f(0.5))
        mask = np.asarray(pixels // 8 == i)
        assert mask.sum() == spp * 8
        expected[mask] = np.broadcast_to(np.asarray(direct.time), expected.shape)[mask]
    np.testing.assert_allclose(np.asarray(ray.time), expected, rtol=1e-6, atol=1e-6)


def test_flat_sensor_static_times(variant_cuda_ad_rgb):
    loader = _loader([_sensor(), _sensor(shutter_open=2.0, shutter_close=2.0)])
    _, flat = loader.next()
    assert flat.shutter_open_time() == 0
    x = (dr.arange(mi.Float, 16) + 0.5) / 16
    rays, _ = flat.sample_ray(mi.Float(0), 0.5, mi.Point2f(x, 0.5), mi.Point2f(0.5))
    assert dr.allclose(rays.time, dr.select(flat.pixel_idx >= 8, 2.0, 0.0))
