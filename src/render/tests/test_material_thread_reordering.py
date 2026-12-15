import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def test_material_thread_reordering(variants_all):
    if not variants_all.startswith("cuda"):
        pytest.skip("Requires OptiX shader execution reordering")

    d = mi.cornell_box()
    d["integrator"].update(max_depth=6, rr_depth=2)
    d["sensor"]["film"].update(width=40, height=32, rfilter={"type": "box"})
    box = d.pop("small-box")
    box["bsdf"] = {
        "type": "mask",
        "opacity": 0.7,
        "material": {"type": "diffuse", "reflectance": .4},
    }
    d["box-group"] = {"type": "shapegroup", "box": box}
    d["box-instance"] = {"type": "instance", "group": {"type": "ref", "id": "box-group"}}
    d["large-box"]["bsdf"] = {"type": "roughdielectric", "alpha": .13}
    scene = mi.load_dict(d, optimize=False)
    assert scene.has_null_shapes()

    def render():
        with dr.kernel_history() as history:
            pixels = mi.render(scene, seed=173, spp=32)
            dr.eval(pixels)
            dr.sync_thread()
        ptx = "\n".join(e.source for e in history if e.uses_optix)
        assert ptx
        return (np.asarray(pixels), ptx.count("call (), _optix_hitobject_reorder"),
                ptx.count("_hint_hit ld.global.nc.u32"))

    params = mi.traverse(scene)
    assert not params["material_thread_reordering"]
    stock, stock_reorders, hints = render()
    assert stock_reorders >= 1 and hints == 0

    params["material_thread_reordering"] = True
    params.update()
    keyed, keyed_reorders, hints = render()
    assert keyed_reorders == stock_reorders and hints > 0

    params["allow_thread_reordering"] = False
    params.update()
    scene_off, reorders, hints = render()
    assert reorders == hints == 0

    params["allow_thread_reordering"] = True
    params.update()
    with dr.scoped_set_flag(dr.JitFlag.ShaderExecutionReordering, False):
        flag_off, reorders, hints = render()
        assert reorders == hints == 0

    for comparison in (keyed, scene_off, flag_off):
        np.testing.assert_allclose(comparison, stock, rtol=2e-5, atol=8e-6)
    assert np.isfinite(stock).all() and np.max(stock) > .1

    # Replacing a BSDF within the same acceleration class may leave its
    # scheduling hint cached. Shading must still use the replacement.
    shape = next(x for x in scene.shapes() if x.id() == "large-box")
    shape.set_bsdf(mi.load_dict({"type": "diffuse", "reflectance": .1}))
    new_keyed, _, _ = render()
    params["material_thread_reordering"] = False
    params.update()
    new_stock, _, hints = render()
    assert hints == 0 and np.max(np.abs(new_stock - stock)) > .01
    np.testing.assert_allclose(new_keyed, new_stock, rtol=2e-5, atol=8e-6)


def test_material_thread_reordering_preliminary(variants_any_cuda):
    transform = mi.ScalarTransform4f
    scene = mi.load_dict({
        "type": "scene",
        "material_thread_reordering": True,
        "rectangle": {
            "type": "rectangle",
            "to_world": transform().translate((-2, 0, 1)),
            "bsdf": {"type": "diffuse", "reflectance": .4},
        },
        "group": {
            "type": "shapegroup",
            "rectangle": {"type": "rectangle", "bsdf": {"type": "dielectric"}},
        },
        "instance": {
            "type": "instance",
            "group": {"type": "ref", "id": "group"},
            "to_world": transform().translate((2, 0, 2)),
        },
    })
    ray = mi.Ray3f(mi.Point3f([-2, 2, 5, -2], 0, 0), mi.Vector3f(0, 0, 1))

    def trace(**kwargs):
        with dr.kernel_history() as history:
            pi = scene.ray_intersect_preliminary(
                ray, reorder=True, active=mi.Bool([True, True, True, False]), **kwargs)
            dr.eval(pi.t, pi.valid, pi.instance_index)
            dr.sync_thread()
        ptx = "\n".join(e.source for e in history if e.uses_optix)
        assert ptx.count("call (), _optix_hitobject_reorder") == 1
        return np.asarray(pi.t), np.asarray(pi.valid), np.asarray(pi.instance_index), ptx

    keyed = trace()
    explicit = trace(reorder_hint=mi.UInt32([0, 3, 2, 1]), reorder_hint_bits=2)
    params = mi.traverse(scene)
    params["material_thread_reordering"] = False
    params.update()
    stock = trace()
    assert "_hint_hit ld.global.nc.u32" in keyed[-1]
    assert "_hint_hit ld.global.nc.u32" not in explicit[-1]
    assert "_hint_hit ld.global.nc.u32" not in stock[-1]
    np.testing.assert_array_equal(keyed[0], [1, 2, np.inf, np.inf])
    np.testing.assert_array_equal(keyed[1], [True, True, False, False])
    assert keyed[2][1] != 0 and np.count_nonzero(keyed[2]) == 1
    for variant in (explicit, stock):
        for observed, expected in zip(variant[:-1], keyed[:-1], strict=True):
            np.testing.assert_array_equal(observed, expected)
