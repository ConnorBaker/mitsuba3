"""Blender AO is a boolean shadow query. Its event mask must preserve authored panes."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


@pytest.mark.parametrize("bsdf", ["diffuse", "null"])
@pytest.mark.parametrize("visible", [True, False])
@pytest.mark.parametrize("emissive", [True, False])
def test_ao_shadow_visibility(variant_cuda_ad_rgb, bsdf, visible, emissive):
    from mitsuba.python.plugins.textures import ambient_occlusion as ao

    # A closed sphere intercepts every hemisphere ray before the AO limit.
    # Camera and indirect rays must still hit a shadow-excluded emitter.
    tex = mi.load_dict({"type": "ambient_occlusion", "channel": "AO",
                        "samples": 4, "distance": 2.})
    shell = {"type": "sphere", "radius": 1., "visible_shadow": visible,
             "bsdf": {"type": bsdf}}
    if emissive:
        shell["emitter"] = {"type": "area"}
    scene = mi.load_dict({
        "type": "scene",
        "shell": shell,
        # Exercise the accelerated shadow path in both cases.
        "outside": {"type": "sphere", "center": [5, 0, 0], "visible_shadow": False},
    })
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f(0.)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    with ao.bound_scene(scene):
        dr.assert_allclose(tex.eval_1(si), float(not visible))
    ray = mi.Ray3f([0, 0, 0], [0, 0, 1])
    shadow = int(mi.RayMask.Secondary) | int(mi.RayMask.Shadow)
    assert bool(dr.all(scene.ray_test(ray)))
    assert bool(dr.all(scene.ray_test(ray, False, ray_mask=int(mi.RayMask.Primary))))
    assert bool(dr.all(scene.ray_test(ray, False, ray_mask=shadow))) == visible
    event = int(mi.RayMask.Shadow)
    assert bool(dr.all(scene.ray_test(ray, False, ray_mask=event))) == visible
    expected_transmission = float(not visible or bsdf == "null")
    dr.assert_allclose(scene.ray_test_tr(ray, ray_mask=shadow), expected_transmission)


def test_ao_shadow_visibility_instances(variant_cuda_ad_rgb):
    """The optimized CUDA mask must match full visibility on mixed query batches."""
    mask = int(mi.RayMask.Secondary) | int(mi.RayMask.Shadow)
    other = int(mi.RayMask.Secondary)
    scene = mi.load_dict({
        "type": "scene",
        "panes": {"type": "shapegroup",
                  "opaque": {"type": "rectangle", "visible_shadow": False,
                             "to_world": mi.ScalarTransform4f().translate([0, 0, .25])},
                  "glass": {"type": "rectangle", "bsdf": {"type": "null"},
                            "to_world": mi.ScalarTransform4f().translate([0, 0, .5])}},
        "left": {"type": "instance", "shapegroup": {"type": "ref", "id": "panes"},
                 "to_world": mi.ScalarTransform4f().translate([-2, 0, 0])},
        "right": {"type": "instance", "shapegroup": {"type": "ref", "id": "panes"},
                  "to_world": mi.ScalarTransform4f().translate([2, 0, 0]),
                  "visible_shadow": False},
        "primary": {"type": "rectangle", "visibility": "primary",
                    "to_world": mi.ScalarTransform4f().translate([0, 0, .125]).scale(4.)},
    })
    ray = mi.Ray3f(mi.Point3f(mi.Float([-2, -2, 2, 2, -2]), 0, 0), [0, 0, 1])
    ray.maxt = mi.Float([.4, 1., .4, 1., 1.])
    active = mi.Bool([True, True, True, True, False])
    for request, expected in (
        (mask, [False, True, False, False, False]),
        # Event alone defaults to secondary and uses the general walk.
        (int(mi.RayMask.Shadow), [False, True, False, False, False]),
        (mi.UInt32([mask, mask, mask, other, mask]), [False, True, False, True, False]),
        (mask & ~int(mi.RayMask.Null), [False] * 5),
    ):
        hit = scene.ray_test(ray, False, ray_mask=request, active=active)
        reference = scene.ray_intersect_preliminary(ray, False, ray_mask=request, active=active)
        np.testing.assert_array_equal(hit, expected)
        np.testing.assert_array_equal(reference.is_valid(), expected)
