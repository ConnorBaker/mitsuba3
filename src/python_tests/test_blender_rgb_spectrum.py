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


def _measured():
    def primary(values):
        return {'type': 'irregular', 'wavelengths': '400 500 600 700', 'values': values}

    return {'type': 'blender_rgb_radiance',
            'color': {'type': 'math', 'expr': 'rgb(2.0,0.25,0.5)'},
            'primary_r': primary('0 0 1 0'),
            'primary_g': primary('0 2 0 0'),
            'primary_b': primary('3 0 0 1')}


def test_measured_primaries(variant_cuda_ad_spectral):
    f = mi.load_dict(_measured())
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wavelengths = mi.Spectrum(400.0, 450.0, 600.0, 700.0)
    with pytest.raises(ValueError, match="sampled radiance"):
        f.eval_3(si)
    dr.assert_allclose(f.eval_1(si), 1.25)
    dr.assert_allclose(f.eval(si), [1.5, 1.0, 2.0, 0.5])
    w, weight = f.sample_spectrum(si, mi.Spectrum(.05, .21, .5, .97))
    si.wavelengths = w
    dr.assert_allclose(weight * f.pdf_spectrum(si), f.eval(si))
    params = mi.traverse(f)
    for key in ('primary_r', 'primary_g', 'primary_b'):
        assert f'{key}.values' in params


@pytest.mark.parametrize('defect', ['incomplete', 'reflectance', 'nonspectral'])
def test_invalid_primaries(variant_cuda_ad_spectral, defect):
    data = _measured()
    if defect == 'incomplete':
        del data['primary_b']
    elif defect == 'reflectance':
        data['type'] = 'blender_rgb_reflectance'
    else:
        data['primary_g'] = 2.0
    with pytest.raises(RuntimeError, match='Three primaries|uniform spectrum'):
        mi.load_dict(data)


@pytest.mark.parametrize("bright_weight", [1.0, 3.0])
def test_measured_emitter_selection(variant_cuda_ad_spectral, bright_weight):
    # A dark drive must still participate according to its sampling_weight.
    # The radiator's optional mean is not part of the area or wavelength PDF.
    dark = _measured()
    dark["color"] = {"type": "math", "expr": "rgb(0.0,0.0,0.0)"}
    field = mi.load_dict(dark)
    with pytest.raises(NotImplementedError, match="scalar drive mean"):
        field.mean()
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wavelengths = mi.Spectrum(500.0)
    dr.assert_allclose(field.eval(si), 0.0)
    scene = mi.load_dict({
        "type": "scene",
        "dark": {"type": "rectangle", "emitter": {"type": "area", "radiance": field}},
        "bright": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([3, 0, 0]),
            "emitter": {"type": "area", "radiance": _measured(), "sampling_weight": bright_weight},
        },
    })
    assert len(scene.emitters()) == 2
    for i, emitter in enumerate(scene.emitters()):
        dr.assert_allclose(scene.pdf_emitter(i), emitter.sampling_weight() / (1.0 + bright_weight))
    index, weight, _ = scene.sample_emitter(mi.Float([0.125, 0.875]))
    dr.assert_allclose(index, [0, 1])
    dr.assert_allclose(weight * scene.pdf_emitter(index), 1.0)
