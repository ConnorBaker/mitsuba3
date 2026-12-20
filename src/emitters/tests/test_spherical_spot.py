"""Finite spotlight interiors share inward support on NEE and BSDF hits."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _scene(z, interior=True, q=1., primary=False, shape="sphere", integrator="path"):
    """Real emitter mixture, with a dark point lamp carrying the remaining mass."""
    data = {
        "type": "scene",
        "integrator": {"type": integrator, **({"max_depth": 2} if integrator == "path" else {})},
        "lamp": {
            "type": shape,
            **({"center": (0., 0., z), "radius": 1.} if shape == "sphere" else {}),
            "visibility": "all" if primary else "secondary", "visible_shadow": False,
            "bsdf": {"type": "null"},
            "emitter": {"type": "blender_lamp", "mode": "SPOT",
                        "cycles_spot_interior": interior, "sampling_weight": 1.,
                        "radiance": {"type": "uniform", "value": 2.5},
                        "cos_half_spot_angle": .8, "spot_smooth": 5.},
        },
    }
    if not primary:
        data["receiver"] = {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": .7}}
    if q != 1.:
        data["dark"] = {"type": "point", "sampling_weight": (1. - q) / q,
                        "position": [3., 0., 3.], "intensity": 0.}
    return mi.load_dict(data)


def _measure(scene, z, seed, width):
    ray = mi.Ray3f(
        mi.Point3f(dr.zeros(mi.Float, width), dr.zeros(mi.Float, width), dr.full(mi.Float, z, width)),
        mi.Vector3f(0., 0., -1.),
    )
    if mi.is_spectral:
        ray.wavelengths = dr.full(type(ray.wavelengths), 550., width)
    sampler = mi.load_dict({"type": "independent"})
    sampler.seed(seed, width)
    image, valid = scene.integrator().sample(scene, sampler, ray)
    dr.eval(image, valid)
    value = np.asarray(image, dtype=np.float32)
    assert np.isfinite(value).all()
    return value


CASES = [
    (0., False, 1., .2, 0.),
    (.55, True, 1., .2, 1.75),
    (-.55, True, 1., .2, 0.),
    (-.55, True, .25, .2, 0.),
    (.55, True, .25, .2, 1.75),
    (0., True, 1., 3., 2.5),
]


@pytest.mark.parametrize("center,interior,pmf,z,expected", CASES)
def test_interior_selection(variant_cuda_ad_rgb, center, interior, pmf, z, expected):
    # An inward Lambertian hemisphere sees constant radiance independent
    # of the selection PMF. Neither strategy sees an outward hemisphere.
    scene = _scene(center, interior, pmf, primary=(z > 1.))
    for seed in (93071, 298549):
        samples = _measure(scene, z, seed, 1 << 18)
        assert abs(samples.mean(dtype=np.float64) - expected) < max(.004, .025 * expected)


def test_real_mixture(variant_cuda_ad_rgb):
    scene = _scene(.0, q=.25)
    index, = [i for i,e in enumerate(scene.emitters())
              if bool(mi.has_flag(e.flags(), mi.EmitterFlags.CyclesSpotInterior))]
    dr.assert_allclose(scene.pdf_emitter(index), .25)
    ref = dr.zeros(mi.Interaction3f, 2)
    ref.p = mi.Point3f(0., 0., mi.Float(-.55, .55))
    # Evaluate the actual scene sample from opposite sides of the center.
    sample = mi.Point2f(.1 if index == 0 else .85, .04)
    ds, weight = scene.sample_emitter_direction(ref, sample, test_visibility=False)
    dr.eval(ds, weight)
    assert not dr.any(ds.delta)
    outward = dr.dot(ds.d, ref.p) >= 0.
    np.testing.assert_array_equal(outward, [False, True])
    np.testing.assert_array_equal(ds.pdf > 0., [True, False])
    dr.assert_allclose(ds.pdf, scene.pdf_emitter_direction(ref, ds))
    dr.assert_allclose(ds.pdf * weight, scene.eval_emitter_direction(ref, ds))
    dr.assert_allclose(weight * ds.pdf, dr.select(outward, 0., mi.Float(2.5)))


def test_primary_origin(variant_cuda_ad_rgb):
    scene = _scene(0., primary=True)
    # Rays point along -z. Only the upper interior origin sees the far side.
    for z, expected in ((.55, 2.5), (-.55, 0.), (0., 0.), (3., 2.5)):
        np.testing.assert_allclose(_measure(scene, z, 1, 16), expected, atol=1e-6)


def test_interior_scope(variant_cuda_ad_rgb):
    with pytest.raises(RuntimeError, match="requires a null sphere"):
        _scene(0., shape="rectangle")
    with pytest.raises(RuntimeError, match="native surface path integrator"):
        _scene(0., integrator="direct")


def test_spot_exterior_unchanged(variant_cuda_ad_rgb):
    def exterior(interior):
        scene = _scene(0., interior, primary=True)
        emitter, = scene.emitters()
        u = (dr.arange(mi.Float, 4096) + .5) / 4096.
        v = u * 17.
        v -= dr.floor(v)
        ref = dr.zeros(mi.Interaction3f, 4096)
        ref.p = mi.Point3f(4. * (u - .5), v, 3.)
        ds, weight = emitter.sample_direction(ref, mi.Point2f(v, u))
        pdf = emitter.pdf_direction(ref, ds)
        proposal = emitter.eval_direction(ref, ds)
        si = mi.SurfaceInteraction3f(ds, ref.wavelengths)
        si.wi = si.to_local(-ds.d)
        si.t = ds.dist
        hit = emitter.eval(si)
        dr.eval(ds, pdf, weight, proposal, hit)
        return tuple(np.array(value, copy=True) for value in (ds.pdf, pdf, weight, proposal, hit))

    baseline, extended = exterior(False), exterior(True)
    for a, b in zip(baseline, extended):
        assert np.isfinite(a).all() and (a > 0.).any()
        np.testing.assert_array_equal(a, b)


def test_spread_refuses_spot_interior(variant_cuda_ad_rgb):
    with pytest.raises(RuntimeError, match="only finite spotlights"):
        mi.load_dict({"type": "blender_lamp", "mode": "AREA_SPREAD",
                      "cycles_spot_interior": True, "tan_half_spread": .5,
                      "normalize_spread": 1.})
