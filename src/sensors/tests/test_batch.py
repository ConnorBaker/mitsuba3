import pytest
import drjit as dr
import mitsuba as mi
import numpy as np


def create_perspective(o, d, fov=34, fov_axis="x", s_open=1.5, s_close=5, near_clip=1.0):
    t = [o[0] + d[0], o[1] + d[1], o[2] + d[2]]

    camera_dict = {
        "type": "perspective",
        "near_clip": near_clip,
        "far_clip": 35.0,
        "focus_distance": 15.0,
        "fov": fov,
        "fov_axis": fov_axis,
        "shutter_open": s_open,
        "shutter_close": s_close,
        "to_world": mi.ScalarTransform4f().look_at(
            origin=o,
            target=t,
            up=[0, 1, 0]
        ),
        "film": {
            "type": "hdrfilm",
            "width": 256,
            "height": 256,
        }
    }

    return mi.load_dict(camera_dict)


def create_batch(sensors, width=512, height=256, s_open=1.5, s_close=5):
    camera_dict = {
        "type": "batch",
        "shutter_open": s_open,
        "shutter_close": s_close,
        "film": {
            "type": "hdrfilm",
            "width": width,
            "height": width,
        }
    }

    for i, sensor in enumerate(sensors):
        camera_dict[f'sensor_{i}'] = sensor

    return mi.load_dict(camera_dict)


origins = [[1.0, 0.0, 1.5], [1.0, 4.0, 1.5]]
directions = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]


@pytest.mark.parametrize("s_open", [0.0, 1.5])
@pytest.mark.parametrize("s_time", [0.0, 3.0])
def test01_create(variant_scalar_rgb, s_open, s_time):
    camera1 = create_perspective(origins[0], directions[0], s_open=s_open, s_close=s_open + s_time)
    camera2 = create_perspective(origins[1], directions[1], s_open=s_open, s_close=s_open + s_time)
    camera = create_batch([camera1, camera2], 512, 256, s_open, s_open + s_time)

    assert dr.allclose(camera.shutter_open(), s_open)
    assert dr.allclose(camera.shutter_open_time(), s_time)
    assert not camera.needs_aperture_sample()
    assert camera.bbox() == mi.BoundingBox3f(*origins)


@pytest.mark.parametrize("s_open", [0.0, 1.5])
@pytest.mark.parametrize("s_time", [0.0, 3.0])
def test02_sample_ray(variants_vec_spectral, s_open, s_time):
    """Check the correctness of the sample_ray() method"""
    near_clip = 1.0
    camera0 = create_perspective(origins[0], directions[0], s_open=s_open, s_close=s_open + s_time)
    camera1 = create_perspective(origins[1], directions[1], s_open=s_open, s_close=s_open + s_time)
    camera = create_batch([camera0, camera1], 512, 256, s_open, s_open + s_time)

    time = 0.5
    wav_sample = [0.5, 0.33, 0.1]
    pos_sample = [[0.2, 0.1, 0.6], [0.6, 0.9, 0.2]]
    aperture_sample = 0 # Not being used

    ray, spec_weight = camera.sample_ray(time, wav_sample, pos_sample, aperture_sample)

    # Importance sample wavelength and weight
    wav, spec = mi.sample_rgb_spectrum(mi.sample_shifted(wav_sample))

    assert dr.allclose(ray.wavelengths, wav)
    assert dr.allclose(mi.unpolarized_spectrum(spec_weight), spec)
    assert dr.allclose(ray.time, time)

    inv_z0 = dr.rcp((camera0.world_transform().inverse() @ ray.d).z)
    inv_z1 = dr.rcp((camera1.world_transform().inverse() @ ray.d).z)
    o0 = mi.Vector3f(origins[0]) + near_clip * inv_z0 * mi.Vector3f(ray.d)
    o1 = mi.Vector3f(origins[1]) + near_clip * inv_z1 * mi.Vector3f(ray.d)
    o = o0
    dr.scatter(o, dr.gather(mi.Vector3f, o1, 2), 2)
    assert dr.allclose(ray.o, o, atol=1e-4)

    # Check that a [(2*i + 1)/(2 * N), 0.5] for i = 0, 1, ..., #cameras
    # `position_sample` generates a ray that points in the camera direction
    position_sample = mi.Point2f([0.25, 0.25, 0.75], [0.5, 0.5, 0.5])
    ray, _ = camera.sample_ray(0, 0, position_sample, 0)
    direction = dr.zeros(mi.Vector3f, 3)
    dr.scatter(direction, mi.Vector3f(directions[0]), mi.UInt32([0, 1]))
    dr.scatter(direction, mi.Vector3f(directions[1]), mi.UInt32([2]))
    assert dr.allclose(ray.d, direction, atol=1e-7)


@pytest.mark.parametrize("integrator", ["path", "prb"])
@pytest.mark.parametrize("count,width,height,crop", [
    (4, 64, 53, (0, 0, 256, 53)),
    (3, 511, 383, (0, 0, 1533, 383)),
    (3, 1920, 65, (0, 0, 5760, 65)),
    (3, 511, 383, (500, 199, 777, 71)),
])
def test_box_filter_preserves_packed_pixel_address(
        variant_cuda_ad_rgb, integrator, count, width, height, crop):
    class PixelAddressSensor(mi.Sensor):
        def __init__(self, props):
            super().__init__(props)
            self.view = props["view_id"]

        def sample_ray(self, time, sample1, sample2, sample3, active=True):
            film = self.film()
            pixel = dr.floor(sample2 * mi.ScalarVector2f(film.crop_size()))
            pixel += mi.ScalarVector2f(film.crop_offset())
            ray = mi.Ray3f(mi.Point3f(self.view / 16, self.view / 32, 0),
                          mi.Vector3f(0, 0, 1), time)
            return ray, mi.Color3f(pixel.x + 1, pixel.y + 1, self.view + 1)

        def to_string(self):
            return "PixelAddressSensor[]"

    plugin = f"packed_pixel_address_{integrator}_{count}_{width}_{crop[0]}"
    mi.register_sensor(plugin, PixelAddressSensor)
    x, y, w, h = crop
    sensor = {
        "type": "batch",
        "film": {
            "type": "hdrfilm",
            "width": count * width, "height": height,
            "crop_width": w, "crop_height": h,
            "crop_offset_x": x, "crop_offset_y": y,
            "pixel_format": "rgb", "rfilter": {"type": "box"},
        },
        "sampler": {"type": "independent", "sample_count": 1},
    }
    for view in range(count):
        sensor[f"sensor_{view}"] = {"type": plugin, "view_id": view}
    scene = mi.load_dict({
        "type": "scene",
        "sensor": sensor,
        "integrator": {"type": integrator, "max_depth": 2},
        "environment": {"type": "constant", "radiance": 1.0},
    })

    # One ray per pixel means two opposite routing errors cannot cancel.
    image = np.asarray(mi.render(scene, seed=251))
    packed_x = x + np.arange(w)[None, :]
    assert (image[..., 0] == packed_x % width + 1).all()
    assert (image[..., 1] == y + np.arange(h)[:, None] + 1).all()
    assert (image[..., 2] == packed_x // width + 1).all()


def test_frozen_packed_box_film(variant_cuda_ad_rgb):
    sensor_desc = {
        "type": "batch",
        "film": {
            "type": "hdrfilm", "width": 126, "height": 39,
            "crop_offset_x": 12, "crop_width": 100,
            "crop_offset_y": 7, "crop_height": 25,
            "rfilter": {"type": "box"},
        },
        "sampler": {"type": "independent", "sample_count": 4},
    }
    for view in range(3):
        sensor_desc[f"view_{view}"] = {
            "type": "perspective",
            "to_world": mi.ScalarAffineTransform4f().look_at(
                origin=[view / 8, 0, -3], target=[0, 0, 0], up=[0, 1, 0]
            ),
        }
    sensor = mi.load_dict(sensor_desc)
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 2},
        "sphere": {
            "type": "sphere",
            "bsdf": {"type": "diffuse", "reflectance": 0.5},
        },
        "environment": {"type": "constant", "radiance": 1.0},
    })

    def render(seed):
        return mi.render(scene, sensor=sensor, seed=seed, spp=4)

    replay = dr.freeze(render)
    results = []
    for seed in (101, 307, 401, 503):
        seed = dr.opaque(mi.UInt32, seed)
        frozen = np.array(replay(seed), copy=True)
        np.testing.assert_array_equal(frozen, np.asarray(render(seed)))
        results.append(frozen)
    assert not np.array_equal(results[0], results[-1])
    assert replay.n_recordings < len(results)
