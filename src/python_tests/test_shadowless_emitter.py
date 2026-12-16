"""Direct visibility and PDF probes for per-emitter shadow suppression."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def scene_dict(blocker, integrator="path"):
    transform = mi.ScalarTransform4f()
    light = {
        "type": "rectangle", "flip_normals": True,
        "bsdf": {"type": "null"},
        "emitter": {"type": "area", "radiance": 3.0},
    }
    return {
        "type": "scene", "integrator": {"type": integrator},
        "occluder": {"type": "rectangle", "bsdf": blocker,
                     "to_world": transform.translate([0, 0, 1.0]).scale(2.0)},
        "ordinary": {**light, "to_world": transform.translate([-0.8, 0, 2.0]).scale(0.35)},
        "unshadowed": {**light, "to_world": transform.translate([0.8, 0, 2.0]).scale(0.35),
                       "emitter": {**light["emitter"], "cast_shadow": False}},
    }


def check_visibility(blocker, ordinary_tr, ordinary_tr_limited):
    scene = mi.load_dict(scene_dict(blocker))
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f(0.0)
    si.n = mi.Normal3f(0, 0, 1)
    samples = ([mi.Point2f(mi.Float([0.25, 0.75]), 0.5)] if dr.is_jit_v(mi.Float)
               else [mi.Point2f(0.25, 0.5), mi.Point2f(0.75, 0.5)])
    witnessed = set()
    for sample in samples:
        ds, raw = scene.sample_emitter_direction(si, sample, False)
        got_ds, got = scene.sample_emitter_direction(si, sample, True)
        shadowless = mi.has_flag(ds.emitter.flags(), mi.EmitterFlags.NoShadow)
        witnessed.update(np.asarray(shadowless).reshape(-1).tolist())
        expected = dr.select(shadowless, 1.0, ordinary_tr)
        assert np.all(np.asarray(ds.pdf) > 0.0) and np.all(np.asarray(raw) > 0.0)
        dr.assert_allclose(raw * ds.pdf, 3.0)
        dr.assert_allclose(scene.pdf_emitter_direction(si, ds), ds.pdf)
        dr.assert_allclose(got_ds.p, ds.p)
        dr.assert_allclose(got, raw * expected)
        dr.assert_allclose(got_ds.pdf, dr.select(expected > 0.0, ds.pdf, 0.0))
        dr.assert_allclose(scene.emitter_transmittance(si, ds, max_interactions=0),
                           dr.select(shadowless, 1.0, ordinary_tr_limited))
    assert witnessed == {False, True}


def opaque_and_null_cases():
    check_visibility({"type": "diffuse"}, 0.0, 0.0)
    check_visibility({"type": "mask", "opacity": 0.25, "bsdf": {"type": "diffuse"}},
                     0.75, 0.0)


def test_shadowless_emitter_scalar(variant_scalar_rgb):
    opaque_and_null_cases()


def test_shadowless_emitters_mixed_cuda_lanes(variant_cuda_ad_rgb):
    opaque_and_null_cases()


def test_shadowless_integrator_scope(variant_scalar_rgb):
    blocker = {"type": "diffuse"}
    scene = mi.load_dict(scene_dict(blocker, "direct"))
    scene.validate_emitter_shadow_support(mi.load_dict({"type": "path"}))
    with pytest.raises(RuntimeError, match="require the native path or direct"):
        scene.validate_emitter_shadow_support(mi.load_dict({"type": "volpath"}))
    with pytest.raises(RuntimeError, match="require the native path or direct"):
        mi.load_dict(scene_dict(blocker, "volpathmis"))
    with pytest.raises(RuntimeError, match="require the native path or direct"):
        mi.render(scene, integrator=mi.load_dict({"type": "ptracer"}))
    with pytest.raises(RuntimeError, match="requires a surface emitter"):
        mi.load_dict({"type": "scene", "light": {"type": "point", "cast_shadow": False}})


def test_nee_only_lamp_preserves_continuous_pdf(variant_scalar_rgb):
    data = scene_dict({"type": "diffuse"})
    data["unshadowed"]["emitter"]["nee_only"] = True
    scene = mi.load_dict(data)
    assert len(scene.emitters()) == 2
    receiver = dr.zeros(mi.SurfaceInteraction3f)
    receiver.n = mi.Normal3f(0, 0, 1)
    for x, sample in ((-0.8, 0.25), (0.8, 0.75)):
        # Start above the blocker to test whether a BSDF ray can see the lamp.
        ray = mi.Ray3f([x, 0, 1.5], [0, 0, 1])
        assert bool(scene.ray_intersect(ray).is_valid()) == (x < 0)
        ds, raw = scene.sample_emitter_direction(receiver, mi.Point2f(sample, 0.5), False)
        assert not ds.delta and ds.pdf > 0.0
        dr.assert_allclose(raw * ds.pdf, 3.0)
        dr.assert_allclose(scene.pdf_emitter_direction(receiver, ds), ds.pdf)
        dr.assert_allclose(scene.emitter_competing_bsdf_pdf(ds, 0.6), 0.6 if x < 0 else 0.0)
    data["unshadowed"]["bsdf"] = {"type": "diffuse"}
    with pytest.raises(RuntimeError, match="requires a null rectangle or disk"):
        mi.load_dict(data)
