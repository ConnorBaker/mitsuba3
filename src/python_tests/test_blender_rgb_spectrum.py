"""Spectral reconstruction of RGB emitter graphs."""

import drjit as dr
import mitsuba as mi
import pytest


@pytest.mark.parametrize("color", [[0.0, 0.0, 0.0], [0.2, 0.5, 0.8], [3.0, 0.1, 1.5]])
def test_emission(variant_cuda_ad_spectral, color):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wavelengths = mi.Spectrum(430.0, 500.0, 610.0, 690.0)
    # RGB computed by a graph, with no spectral interpretation inside the graph.
    graph = {
        "type": "math",
        "in0": {"type": "layer_weight", "weight_type": "FACING", "blend": 0.5},
        "expr": f"rgb({color[0]}, {color[1]}, {color[2]}) + (0 * in[0])",
    }
    si.sh_frame = mi.Frame3f([0.0, 0.0, 1.0])
    si.wi = mi.Vector3f(0.0, 0.0, 1.0)
    src = mi.load_dict({"type": "blender_rgb_radiance", "color": graph})
    ref = mi.load_dict({"type": "d65", "color": mi.ScalarColor3f(*color)})
    dr.assert_allclose(src.eval(si), ref.eval(si), rtol=5.0e-5, atol=2.0e-7)
    u = mi.Spectrum(0.01, 0.24, 0.54, 0.79)
    w, weight = src.sample_spectrum(si, u)
    si.wavelengths = w
    dr.assert_allclose(src.pdf_spectrum(si) * weight, ref.eval(si), rtol=5.0e-5, atol=2.0e-7)


def test_reflectance_graph(variant_cuda_ad_spectral):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wavelengths = mi.Spectrum(430.0, 500.0, 610.0, 690.0)
    graph = {"type": "math", "expr": "hsv_to_rgb(rgb_to_hsv(rgb(0.2,0.5,0.8)))"}
    src = mi.load_dict({"type": "blender_rgb_reflectance", "color": graph})
    ref = mi.load_dict({"type": "srgb", "color": mi.ScalarColor3f(0.2, 0.5, 0.8)})
    dr.assert_allclose(src.eval(si), ref.eval(si), rtol=5.0e-5, atol=2.0e-7)


@pytest.mark.parametrize("name", ["blender_rgb_radiance", "blender_rgb_reflectance"])
def test_passthrough_rgb(variant_cuda_ad_rgb, name):
    si = dr.zeros(mi.SurfaceInteraction3f)
    graph = {"type": "math", "expr": "rgb(2.0, 0.6, 0.1)"}
    field = mi.load_dict({"type": name, "color": graph})
    dr.assert_allclose(field.eval(si), [2.0, 0.6, 0.1])
    dr.assert_allclose(field.eval_3(si), [2.0, 0.6, 0.1])


def test_spectral_reflectance_with_hdr_channels(variant_cuda_ad_spectral):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wavelengths = mi.Spectrum(420.0, 515.0, 575.0, 695.0)
    graph = {"type": "math", "expr": "rgb(2.0, 0.6, 0.1)"}
    field = mi.load_dict({"type": "blender_rgb_reflectance", "color": graph})
    ref = mi.load_dict({"type": "srgb", "color": mi.ScalarColor3f(1.0, 0.3, 0.05)})
    dr.assert_allclose(field.eval(si), 2.0 * ref.eval(si), rtol=5e-5, atol=1e-6)
