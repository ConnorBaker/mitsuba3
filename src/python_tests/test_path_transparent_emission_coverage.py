"""Coverage through the dark side of a one-sided null emitter."""

import drjit as dr
import mitsuba as mi


def test_path_transparent_null_emitter(variant_scalar_rgb):
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 2, "film_transparent": True},
        "panel": {
            "type": "rectangle",
            "bsdf": {"type": "null"},
            "emitter": {"type": "area", "radiance": 2.0},
        },
        "environment": {"type": "constant", "radiance": 0.7},
    }, optimize=False)
    sampler = mi.load_dict({"type": "independent"})
    for side, radiance, covered in ((-1, 0., False), (1, 2., True)):
        ray = mi.Ray3f([0, 0, side], [0, 0, -side])
        assert scene.ray_intersect(ray).is_valid()
        sampler.seed(19)
        value, visible = scene.integrator().sample(scene, sampler, ray, None, True)
        dr.assert_allclose(value, radiance)
        assert bool(visible) == covered
