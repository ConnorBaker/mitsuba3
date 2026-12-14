import pytest
import drjit as dr
import mitsuba as mi
import numpy as np

def test01_parse_fov(variant_scalar_rgb):
    # Focal length re-calculation tests:
    props = mi.Properties()
    props["focal_length"] = "50mm"
    assert dr.allclose(mi.parse_fov(props, aspect=0.5), 21.90213966369629)
    assert dr.allclose(mi.parse_fov(props, aspect=1.0), 34.02204132080078)
    assert dr.allclose(mi.parse_fov(props, aspect=1.5), 39.597713470458984)
    props["focal_length"] = "25mm"
    assert dr.allclose(mi.parse_fov(props, aspect=1.0), 62.923526763916016)
    props["fov_axis"] = "y" # should have no effect
    assert dr.allclose(mi.parse_fov(props, aspect=1.0), 62.923526763916016)

    # Direct FOV input tests with aspect == 1.0:
    props = mi.Properties()
    props["fov"] = 35.0
    assert dr.allclose(mi.parse_fov(props, aspect=1.0), 35.0)
    for axis in ["x", "y", "smaller", "larger"]:
        # Should have no effect:
        props["fov_axis"] = axis
        assert dr.allclose(mi.parse_fov(props, aspect=1.0), 35.0)
    props["fov_axis"] = "diagonal"
    assert dr.allclose(mi.parse_fov(props, aspect=1.0), 25.137083053588867)

    # Direct FOV input tests with aspect != 1.0:
    props = mi.Properties()
    props["fov"] = 35.0
    for axis, result in [
        ("x", 35.0), ("smaller", 35.0),
        ("y", 17.917831420898438), ("larger", 17.917831420898438),
        ("diagonal", 16.052263259887695)
    ]:
        props["fov_axis"] = axis
        assert dr.allclose(mi.parse_fov(props, aspect=0.5), result)
    for axis, result in [
        ("x", 35.0), ("larger", 35.0),
        ("y", 50.6234245300293), ("smaller", 50.6234245300293),
        ("diagonal", 29.399948120117188)
    ]:
        props["fov_axis"] = axis
        assert dr.allclose(mi.parse_fov(props, aspect=1.5), result)

def test02_perspective_projection(variant_scalar_rgb):
    assert dr.allclose(mi.perspective_projection(
        film_size=[128,32],
        crop_size=[16,8],
        crop_offset=[8,4],
        fov_x = 35.0,
        near_clip = 10.0,
        far_clip = 1000.0).matrix,
        mi.Matrix4f([[-12.686378479003906, 0.0, 3.5, 0.0],
                     [0.0, -25.372756958007812, 1.5, 0.0],
                     [0.0, 0.0, 1.010101079940796, -10.1010103225708],
                     [0, 0, 1, 0]]))


def test03_trampoline(variants_vec_backends_once_rgb):
    class DummySensor(mi.Sensor):
        def __init__(self, props):
            mi.Sensor.__init__(self, props)
            self.m_needs_sample_2 = True

        def traverse(self, callback):
            super().traverse(callback)
            callback.put('to_world', self.m_to_world,
                         mi.ParamFlags.NonDifferentiable)

        def to_string(self):
            return f"DummySensor ({self.m_needs_sample_2})"

    mi.register_sensor('dummy_sensor', DummySensor)
    sensor = mi.load_dict({
        'type': 'dummy_sensor'
    })

    assert str(sensor) == "DummySensor (True)"

    params = mi.traverse(sensor)
    assert 'to_world' in params
    transform = mi.ScalarTransform4f.translate([1, 2, 3]).rotate([0, 1, 0], 45)
    params['to_world'] = transform
    params.update()
    params = mi.traverse(sensor)
    assert dr.allclose(params['to_world'].matrix,
                       transform.matrix)
    assert dr.allclose(sensor.world_transform().matrix,
                       transform.matrix)


@pytest.mark.parametrize("integrator", ["path", "prb"])
@pytest.mark.parametrize("crop", [(1920, 1080, 0, 0), (511, 383, 3517, 2641)])
def test_box_filter_preserves_sensor_pixel_address(variant_cuda_ad_rgb, integrator, crop):
    width, height, offset_x, offset_y = crop

    class PixelAddressSensor(mi.Sensor):
        def sample_ray(self, time, sample1, sample2, sample3, active=True):
            film = self.film()
            pixel = dr.floor(sample2 * mi.ScalarVector2f(film.crop_size()))
            pixel += mi.ScalarVector2f(film.crop_offset())
            ray = mi.Ray3f(mi.Point3f(0), mi.Vector3f(0, 0, 1), time)
            return ray, mi.Color3f(pixel.x + 1, pixel.y + 1, 1)

        def sample_ray_differential(self, time, sample1, sample2, sample3, active=True):
            ray, weight = self.sample_ray(time, sample1, sample2, sample3, active)
            return mi.RayDifferential3f(ray), weight

        def to_string(self):
            return "PixelAddressSensor[]"

    plugin = f"pixel_address_{integrator}_{width}"
    mi.register_sensor(plugin, PixelAddressSensor)
    scene = mi.load_dict({
        "type": "scene",
        "sensor": {
            "type": plugin,
            "film": {
                "type": "hdrfilm",
                "width": width + 2 * offset_x, "height": height + 2 * offset_y,
                "crop_width": width, "crop_height": height,
                "crop_offset_x": offset_x, "crop_offset_y": offset_y,
                "pixel_format": "rgb", "rfilter": {"type": "box"},
            },
            "sampler": {"type": "independent", "sample_count": 1},
        },
        "integrator": {"type": integrator, "max_depth": 2},
        "environment": {"type": "constant", "radiance": 1.0},
    })
    image = np.asarray(mi.render(scene, seed=251))
    # Trace one ray per pixel so opposite routing errors cannot cancel.
    expected_x = np.arange(width)[None, :] + offset_x + 1
    expected_y = np.arange(height)[:, None] + offset_y + 1
    assert (image[..., 0] == expected_x).all()
    assert (image[..., 1] == expected_y).all()
    assert (image[..., 2] == 1).all()
