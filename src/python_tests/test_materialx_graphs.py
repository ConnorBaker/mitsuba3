"""Expand native MaterialX 1.39 graphs on a private document."""

import numpy as np
import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx


def _material():
    doc = mx.createDocument()
    surface = doc.addNode('open_pbr_surface', 'Surface', 'surfaceshader')
    doc.addMaterialNode('Paint', surface)
    return doc, surface


@pytest.mark.parametrize('origin', ['upper_left', 'lower_left'])
def test_native_checkerboard_and_adjustments(variant_cuda_ad_rgb, origin):
    import drjit as dr
    import mitsuba as mi

    doc, shader = _material()
    checker = doc.addNode('checkerboard', 'Pattern', 'color3')
    checker.setInputValue('color1', mx.Color3(1., 0., 0.))
    checker.setInputValue('color2', mx.Color3(0., 0., 1.))
    checker.setInputValue('uvtiling', mx.Vector2(2., 4.))
    hsv = doc.addNode('hsvadjust', 'Hue', 'color3')
    hsv.setConnectedNode('in', checker)
    hsv.setInputValue('amount', mx.Vector3(.5, 1., 1.))
    shader.setConnectedNode('base_color', hsv)
    before = mx.writeToXmlString(doc)
    params = load_materialx(doc, uv_origin=origin)['bsdf']
    assert mx.writeToXmlString(doc) == before
    field = mi.load_dict(params['base_color'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    # Blue rotates to yellow. Red rotates to cyan. Negative U exercises
    # MaterialX modulo with a negative, odd dividend.
    for u, v, expected in [
        (.1, .1, (1., 1., 0.)), (-.1, .1, (0., 1., 1.)),
        (.1, .3, (0., 1., 1.)), (.6, .3, (1., 1., 0.)),
    ]:
        si.uv = mi.Point2f(u, 1 - v if origin == 'upper_left' else v)
        actual = np.array(field.eval_3(si)).reshape(3)
        np.testing.assert_allclose(actual, expected, atol=2e-6)
    assert mi.load_dict(params) is not None


def test_shared_graph_and_named_channels(variant_cuda_ad_rgb):
    doc, shader = _material()
    graph = doc.addNodeGraph('Colors')
    correction = graph.addNode('saturate', 'Desaturate', 'color3')
    correction.setInputValue('in', mx.Color3(.1, .5, .75))
    correction.setInputValue('amount', 0.)
    correction.setInputValue('lumacoeffs', mx.Color3(.25, .5, .25))
    channels = graph.addNode('separate3', 'Channels', 'multioutput')
    channels.setConnectedNode('in', correction)
    out = graph.addOutput('green', 'float')
    out.setConnectedNode(channels)
    out.setOutputString('outg')
    shader.setConnectedOutput('base_weight', out)
    shader.setConnectedOutput('specular_roughness', out)
    params = load_materialx(doc)['bsdf']
    assert params['base_weight'] == pytest.approx(.4625)
    assert params['specular_roughness'] == params['base_weight']


@pytest.mark.parametrize('clamp,expected', [(True, .2), (False, -.1)])
def test_native_range_signed_gamma(variant_cuda_ad_rgb, clamp, expected):
    doc, shader = _material()
    node = doc.addNode('range', 'Signed', 'float')
    node.setInputValue('in', .25)
    node.setInputValue('inlow', .5)
    node.setInputValue('inhigh', 1.5)
    node.setInputValue('gamma', 2.)
    node.setInputValue('outlow', .2)
    node.setInputValue('outhigh', .8)
    node.setInputValue('doclamp', clamp)
    shader.setConnectedNode('base_weight', node)
    assert load_materialx(doc)['bsdf']['base_weight'] == pytest.approx(expected)


def test_scalar_tiling_on_vector_image(variant_cuda_ad_rgb, tmp_path):
    import mitsuba as mi

    doc, shader = _material()
    graph = doc.addNodeGraph('Pattern')
    graph.addInput('tiling', 'float').setValue(3.)
    expand = graph.addNode('convert', 'Expand', 'vector2')
    expand.addInput('in', 'float').setInterfaceName('tiling')
    image = graph.addNode('tiledimage', 'Albedo', 'color3')
    image.setConnectedNode('uvtiling', expand)
    image.setInputValue('file', 'color.exr', 'filename')
    out = graph.addOutput('color', 'color3')
    out.setConnectedNode(image)
    shader.setConnectedOutput('base_color', out)
    mi.Bitmap(np.ones((4, 4, 3), np.float32)).write(str(tmp_path / 'color.exr'))
    params = load_materialx(doc, directory=tmp_path)['bsdf']
    tex = params['base_color']
    assert tex['type'] == 'bitmap'
    point = tex['to_uv'] @ mi.ScalarPoint3f(.1, .2, 0.)
    np.testing.assert_allclose(np.array(point).reshape(3), (.3, .4, 0.), atol=1e-6)
    assert mi.load_dict(params) is not None


def test_procedural_secondary_uv_refused(variant_cuda_ad_rgb):
    doc, shader = _material()
    uv = doc.addNode('texcoord', 'Second', 'vector2')
    uv.setInputValue('index', 1)
    checker = doc.addNode('checkerboard', 'Pattern', 'color3')
    checker.setConnectedNode('texcoord', uv)
    shader.setConnectedNode('base_color', checker)
    with pytest.raises(MaterialXError, match='primary UVs'):
        load_materialx(doc)
