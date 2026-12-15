"""Exercise CUDA virtual dispatch and verify the fused call against its two original pieces."""
import drjit as dr
import mitsuba as mi
import numpy as np

from numpy.testing import assert_allclose, assert_array_equal


def _scenario():
    t = dr.linspace(mi.Float, 0, 1, 64)
    z = dr.select(t < .7, 1., -1.)
    si = dr.zeros(mi.SurfaceInteraction3f, 64)
    si.wi = dr.normalize(mi.Vector3f(.85 * t, .32 - t, z))
    si.uv = mi.Point2f(t, 1.0 - t)
    si.sh_frame = mi.Frame3f(mi.Normal3f(0., 0., 1.))
    si.n = si.sh_frame.n
    si.dp_du = mi.Vector3f(1., 0., 0.)
    si.dp_dv = mi.Vector3f(0., 1., 0.)
    si.min_alpha = dr.select(t > .3, .07, 0.)
    wo = dr.normalize(mi.Vector3f(.4 - .5 * t, .31, dr.select(t < .55, 1., -1.)))
    return si, wo, t, mi.Point2f(.02 + .95 * t, .92 - .84 * t), (t > .03) & (t < .97)


def _same(a, b):
    dr.eval(a,b)
    assert_array_equal(np.array(a), np.array(b))


def _compare_separate(ptr, ctx, si, wo, s1, s2, active, received):
    direct_value, direct_pdf = ptr.eval_pdf(ctx, si, wo, active)
    sample, weight = ptr.sample(ctx, si, s1, s2, active)
    value, pdf, candidate, candidate_weight = received
    _same(value, direct_value)
    _same(pdf, direct_pdf)
    _same(candidate_weight, weight)
    for name in ("wo", "pdf", "eta", "sampled_type", "sampled_component",
                 "sampled_roughness_squared"):
        _same(getattr(sample, name), getattr(candidate, name))


def test_blender_combined_dispatch(variant_cuda_ad_rgb):
    from mitsuba.python.ad.bsdfs.blender_principled import BlenderPrincipledBSDF
    seen = []

    class Counted(BlenderPrincipledBSDF):
        def fetch_attributes(self, si, active):
            seen.append(1)
            return super().fetch_attributes(si, active)

    mi.register_bsdf("test_combined_counted", lambda props: Counted(props))

    class Custom(Counted):
        def eval_pdf(self, *args):
            value, pdf = super().eval_pdf(*args)
            return value * .5, pdf

    mi.register_bsdf("test_combined_custom", lambda props: Custom(props))
    materials = [
         {"type": "test_combined_counted", "cycles_tables": True, "transmission": .43, "alpha": .71,
          "metallic": .2, "anisotropic": .3, "sheen": .19, "clearcoat": .21,
          "base_color": {"type": "checkerboard", "color0": {"type": "rgb", "value": [0.13, 0.31, 0.72]},
                         "color1": {"type": "rgb", "value": [0.7, 0.22, 0.14]}}},
         {"type": "blender_principled", "transmission": .43, "alpha": .71,
          "metallic": .2, "anisotropic": .3, "sheen": .19, "clearcoat": .21},
         {"type": "open_pbr_surface", "layer_model": "openpbr_coat", "fuzz_weight": .2,
          "specular_roughness_anisotropy": .4},
         {"type": "blender_glass", "distribution": "multi_ggx"},
         {"type": "diffuse"},
         {"type": "test_combined_custom", "cycles_tables": True},
    ]
    example = _scenario()
    for material in materials:
        obj = mi.load_dict(material)
        ptr = mi.BSDFPtr(obj)
        for context in (mi.BSDFContext(), mi.BSDFContext(mi.TransportMode.Importance)):
            seen.clear()
            fused = ptr.eval_pdf_sample(context, *example)
            dr.eval(*fused)
            dr.sync_thread()
            calls = len(seen)
            if material["type"] == "test_combined_counted":
                assert calls == 1
            if material["type"] == "test_combined_custom":
                assert calls == 2
            _compare_separate(ptr, context, *example, fused)


def test_blender_combined_roughness_gradient(variant_cuda_ad_rgb):
    # Differentiate both execution paths from independent active roughness variables.
    def gradient(fused):
        obj = mi.load_dict({"type": "blender_principled", "cycles_tables": True,
                            "roughness": .44, "metallic": .15})
        params = mi.traverse(obj)
        roughness = params["roughness.value"]
        dr.enable_grad(roughness)
        params["roughness.value"] = roughness
        params.update()
        ptr = mi.BSDFPtr(obj)
        ctx = mi.BSDFContext()
        si, wo, s1, s2, active = _scenario()
        if fused:
            value, pdf, _, weight = ptr.eval_pdf_sample(ctx, si, wo, s1, s2, active)
        else:
            value, pdf = ptr.eval_pdf(ctx, si, wo, active)
            _, weight = ptr.sample(ctx, si, s1, s2, active)
        dr.backward(dr.sum(dr.sum(value + weight)) + dr.sum(pdf))
        return float(np.array(dr.grad(roughness)).item())

    expected_gradient = gradient(False)
    actual_gradient = gradient(True)
    assert np.isfinite(expected_gradient) and abs(expected_gradient) > 1e-6
    assert_allclose(actual_gradient, expected_gradient, atol=1e-4, rtol=1e-5)
