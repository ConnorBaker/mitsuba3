"""MaterialX Color3 semantics at an unpolarized spectral boundary."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx


def _material():
    doc = mx.createDocument()
    surface = doc.addNode('open_pbr_surface', 'Surface', 'surfaceshader')
    doc.addMaterialNode('Sample', surface)
    return doc, surface


@pytest.mark.parametrize('adjust', [False, True])
def test_rgb_image_graph(variant_cuda_ad_spectral, tmp_path, adjust):
    doc, surface = _material()
    filename = tmp_path / 'color.png'
    mi.Bitmap(np.full((2, 2, 3), (190, 88, 141), dtype=np.uint8)).write(str(filename))
    image = doc.addNode('image', 'Image', 'color3')
    image.setInputValue('file', str(filename), 'filename')
    image.setColorSpace('srgb_texture')
    if adjust:
        hsv = doc.addNode('hsvadjust', 'Hue', 'color3')
        hsv.setConnectedNode('in', image)
        hsv.setInputValue('amount', mx.Vector3(.3, 1., 1.))
        surface.setConnectedNode('base_color', hsv)
    else:
        surface.setConnectedNode('base_color', image)
    surface.setInputValue('specular_color', mx.Color3(.3, .2, .1))
    original = mx.writeToXmlString(doc)
    params = load_materialx(doc)['bsdf']
    assert mx.writeToXmlString(doc) == original
    assert params['specular_color']['type'] == 'rgb'
    assert params['base_color']['type'] == 'blender_rgb_reflectance'
    graph = params['base_color']['color']
    assert graph['type'] == ('math' if adjust else 'bitmap')
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f(.14, .22)
    si.wi = mi.Vector3f(0., 0., 1.)
    si.wavelengths = mi.Spectrum(430., 500., 610., 690.)
    rgb = [v[0] for v in mi.load_dict(graph).eval_3(si)]
    assert max(rgb) - min(rgb) > .2
    ref = mi.load_dict({'type': 'srgb', 'color': mi.ScalarColor3f(*rgb)}).eval(si)
    actual = mi.load_dict(params).fetch_attributes(si, True).base_color
    dr.assert_allclose(actual, ref, rtol=5.e-5, atol=2.e-6)


def test_rgb_to_spectral_export(variant_cuda_ad_rgb):
    doc, surface = _material()
    checker = doc.addNode('checkerboard', 'Pattern', 'color3')
    checker.setInputValue('color1', mx.Color3(.5, .1, .9))
    checker.setInputValue('color2', mx.Color3(.3, .8, .2))
    sockets = ('base_color', 'specular_color', 'transmission_color', 'coat_color', 'fuzz_color')
    for name in (*sockets, 'emission_color'):
        surface.setConnectedNode(name, checker)
    surface.setInputValue('emission_luminance', 2.)
    rgb = load_materialx(doc, luminance_scale=3.)
    marked = load_materialx(doc, luminance_scale=3., reconstruct_rgb_spectra=True)
    for name in sockets:
        field = rgb['bsdf'][name]
        assert field['type'] == 'math'
        assert marked['bsdf'][name] == {'type': 'blender_rgb_reflectance', 'color': field}
    assert marked['emitter']['radiance'] == {
        'type': 'blender_rgb_radiance', 'color': rgb['emitter']['radiance']}
    assert rgb == load_materialx(doc, luminance_scale=3.)


def test_spectral_bulk_guard(variant_cuda_ad_spectral):
    doc, surface = _material()
    surface.setInputValue('transmission_weight', 1.)
    surface.setInputValue('transmission_color', mx.Color3(.1, .8, .5))
    surface.setInputValue('transmission_depth', 1.)
    with pytest.raises(MaterialXError, match='spectral medium'):
        load_materialx(doc, scene_units_per_meter=1.)
