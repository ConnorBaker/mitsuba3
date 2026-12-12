"""Pupil geometry, focus and camera connection densities."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def lens(kind, **properties):
    spec = {
        "type": kind, "near_clip": 0.25, "far_clip": 12.,
        "focus_distance": 3., "aperture_radius": 0.2,
        "pixel_aspect_ratio": 1.5,
        "film": {"type": "hdrfilm", "width": 16, "height": 12},
    }
    if kind == "orthographic":
        # Orthographic scale specifies the film extent in scene units.
        spec["to_world"] = mi.ScalarAffineTransform4f().scale([5, 5, 1])
    else:
        spec["principal_point_offset_x"] = 0.15
    return mi.load_dict({**spec, **properties})


def project(ray, depth):
    return ray((depth - ray.o.z) / ray.d.z)


@pytest.mark.parametrize("kind", ["thinlens", "orthographic"])
@pytest.mark.parametrize("blades,rotation,ratio", [
    (0, 0., 1.), (0, 0., 2.), (3, 0., 2.), (5, math.pi / 2, 0.75),
])
def test_aperture_shape(variants_all_backends_once, kind, blades, rotation, ratio):
    camera = lens(kind, aperture_blades=blades, aperture_rotation=rotation,
                  aperture_ratio=ratio)
    assert camera.needs_aperture_sample()
    pos = [0.375, 0.5]
    sample = [0., 1.]
    ray, _ = camera.sample_ray(0., 0.5, pos, sample)
    central, _ = lens(kind).sample_ray(0., 0.5, pos, [0.5, 0.5])
    assert dr.allclose(ray.o.z, 0.25)
    assert dr.allclose(project(ray, 3.), project(central, 3.), atol=2e-6)
    offset = project(ray, 0.) - project(central, 0.)
    if blades:
        # First vertex in image coordinates. The camera's +x points left.
        angle = rotation + math.pi / blades
        expected = [-0.2 * math.cos(angle) / ratio, 0.2 * math.sin(angle), 0.]
        area = 0.5 * blades * math.sin(2 * math.pi / blades)
    else:
        disk = mi.warp.square_to_uniform_disk_concentric(sample)
        expected = mi.Vector3f(0.2 * disk.x / ratio, 0.2 * disk.y, 0.)
        area = math.pi
    assert dr.allclose(offset, expected, atol=2e-6)

    if kind == "thinlens":
        # The adjoint connection must choose the same pupil point. Its
        # density is uniform in pupil area, converted to solid angle.
        it = dr.zeros(mi.Interaction3f)
        it.p = project(ray, 3.)
        ds, weight = camera.sample_direction(it, sample)
        assert dr.allclose(ds.p, project(ray, 0.), atol=2e-6)
        assert dr.allclose(ds.uv, [6, 6])
        assert dr.allclose(ds.pdf, ds.dist**2 / (ray.d.z * 0.2**2 * area / ratio))
        assert dr.any(weight > 0)
    else:
        assert dr.allclose(ray.cone.width, central.cone.width)
        plain = lens(kind, aperture_radius=0.)
        assert not plain.needs_aperture_sample()
        parallel, _ = plain.sample_ray(0., 0.5, pos, sample)
        assert dr.allclose(parallel.d, [0., 0., 1.])
        assert dr.allclose(project(ray, 3.), project(parallel, 3.), atol=2e-6)


@pytest.mark.parametrize("kind", ["thinlens", "orthographic"])
def test_aperture_parameters(variants_all_backends_once, kind):
    camera = lens(kind)
    params = mi.traverse(camera)
    ref, _ = camera.sample_ray(0., 0.5, [0.5, 0.5], [0.5, 0.5])
    params["focus_distance"] = 2.
    params["aperture_radius"] = 0.1
    params.update()
    ray, _ = camera.sample_ray(0., 0.5, [0.5, 0.5], [1., 0.5])
    assert dr.allclose(project(ray, 2.), project(ref, 2.), atol=2e-6)
    assert dr.allclose(dr.norm(project(ray, 0.) - project(ref, 0.)), 0.1)
    params["focus_distance"] = 0.
    with pytest.raises(RuntimeError, match="focus_distance"):
        params.update()


@pytest.mark.parametrize("key,value", [
    ("aperture_blades", 2), ("aperture_radius", -0.5),
    ("aperture_ratio", 0.), ("focus_distance", -1.),
])
def test_aperture_validation(variants_all_backends_once, key, value):
    for kind in ("thinlens", "orthographic"):
        with pytest.raises(RuntimeError, match=key):
            lens(kind, **{key: value})
