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


def test_spectral_absorbing_solid(variant_cuda_ad_spectral):
    doc, surface = _material()
    surface.setInputValue('transmission_weight', 1.)
    surface.setInputValue('transmission_color', mx.Color3(.1, .8, .5))
    surface.setInputValue('transmission_depth', 1.)
    result = load_materialx(doc, scene_units_per_meter=2.)
    assert result['bsdf']['transmission_color'] == 1.
    medium = mi.load_dict(result['interior'])
    mei = dr.zeros(mi.MediumInteraction3f)
    mei.wavelengths = mi.Spectrum(430., 481., 590., 680.)
    _, _, sigma = medium.get_scattering_coefficients(mei)
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wavelengths = mei.wavelengths
    value = mi.load_dict({'type': 'srgb', 'color': mi.ScalarColor3f(.1, .8, .5)})
    # The default MaterialX length unit for OpenPBR is one centimetre.
    dr.assert_allclose(dr.exp(-.02 * sigma), dr.clip(value.eval(si), .001, 1.), atol=2.e-6)
    surface.setInputValue('transmission_scatter', mx.Color3(.1, .1, .1))
    with pytest.raises(MaterialXError, match='transmission_scatter'):
        load_materialx(doc, scene_units_per_meter=2.)


@pytest.mark.parametrize('textured', [False, True])
def test_spectral_emission_below_coat(variant_cuda_ad_spectral, textured):
    doc, surface = _material()
    surface.setInputValue('coat_weight', .5)
    surface.setInputValue('coat_color', mx.Color3(.32, .45, .81))
    surface.setInputValue('coat_ior', 1.5)
    surface.setInputValue('coat_roughness', 0.)
    surface.setInputValue('emission_luminance', 4.)
    if textured:
        checker = doc.addNode('checkerboard', 'Pattern', 'color3')
        checker.setInputValue('color1', mx.Color3(.5, .1, .9))
        checker.setInputValue('color2', mx.Color3(.3, .8, .2))
        surface.setConnectedNode('emission_color', checker)
        surface.setConnectedNode('coat_color', checker)
    else:
        surface.setInputValue('emission_color', mx.Color3(.8, .5, .7))
    params = load_materialx(doc, layer_model='cycles', luminance_scale=2.)
    graph = params['emitter']['radiance']
    assert graph['type'] == 'blender_layered_emission'
    if textured:
        assert graph['radiance']['type'] == 'blender_rgb_radiance'
        assert graph['clearcoat_tint']['type'] == 'blender_rgb_reflectance'
    surface.setInputValue('coat_weight', 0.)
    bare = load_materialx(doc, layer_model='cycles', luminance_scale=2.)
    coated = mi.load_dict(params['emitter'])
    source = mi.load_dict(bare['emitter'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f(.18, .35)
    si.wi = mi.Vector3f(0., 0., 1.)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wavelengths = mi.Spectrum(430., 500., 610., 690.)
    if textured:
        tint = mi.load_dict(graph['clearcoat_tint']).eval(si)
    else:
        color = mi.ScalarColor3f(.32, .45, .81)
        tint = mi.load_dict({'type': 'srgb', 'color': color}).eval(si)
    # At normal incidence .04 reflects. Half the source has no coating.
    expected = source.eval(si) * (.5 + .5 * .96 * tint)
    assert dr.all(expected > 0., axis=None)
    dr.assert_allclose(coated.eval(si), expected, atol=3.e-6, rtol=1.e-5)
