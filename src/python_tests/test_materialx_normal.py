"""MaterialX 1.39 normalmap inputs on OpenPBR base and coat."""

import math

import numpy as np
import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx


def _normal(layer='geometry_normal'):
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Surface', 'surfaceshader')
    doc.addMaterialNode('Paint', shader)
    normal = doc.addNode('normalmap', 'Normal', 'vector3')
    shader.setConnectedNode(layer, normal)
    if layer == 'geometry_coat_normal':
        shader.setInputValue('coat_weight', .5)
    return doc, shader, normal


@pytest.mark.parametrize('layer', ['geometry_normal', 'geometry_coat_normal'])
@pytest.mark.parametrize('scale', [2., (.5, 2.)])
def test_normalmap_scale_and_spaces(tmp_path, layer, scale):
    doc, shader, normal = _normal(layer)
    normal.setInputValue('in', mx.Vector3(.75, .25, .875))
    sx, sy = scale if isinstance(scale, tuple) else (scale, scale)
    normal.setInputValue('scale', mx.Vector2(sx, sy) if isinstance(scale, tuple) else scale)
    path = tmp_path / 'normal.mtlx'
    mx.writeToXmlFile(doc, str(path))
    result = load_materialx(path, layer_model='cycles')
    tangent = np.array([.5 * sx, -.5 * sy, .75])
    expected = .5 + tangent * (.5 / np.linalg.norm(tangent))
    np.testing.assert_allclose(result['bsdf'][layer + 'map']['value'], expected)
    assert shader.getInput(layer).getConnectedNode().getName() == 'Normal'


@pytest.mark.parametrize('encoded', [(0, 0, 0), (.5, .5, .5), (.5, .5, 1.)])
def test_degenerate_map(encoded):
    doc, _, normal = _normal()
    normal.setInputValue('in', mx.Vector3(*encoded))
    bsdf = load_materialx(doc)['bsdf']
    assert bsdf['geometry_normalmap'] == {'type': 'rgb', 'value': [.5, .5, 1.]}


def test_custom_frame_requires_explicit_handling():
    doc, _, normal = _normal()
    normal.setInputValue('bitangent', mx.Vector3(0., -1., 0.))
    with pytest.raises(MaterialXError, match='bitangent'):
        load_materialx(doc)
    doc, shader, _ = _normal()
    shader.setInputValue('geometry_tangent', mx.Vector3(1., 0., 0.))
    with pytest.raises(MaterialXError, match='geometry_tangent'):
        load_materialx(doc)


@pytest.mark.parametrize('graph', [True, False])
def test_normal_survives_standard_surface_translation(graph):
    doc = mx.createDocument()
    shader = doc.addNode('standard_surface', 'Surface', 'surfaceshader')
    doc.addMaterialNode('Paint', shader)
    parent = doc.addNodeGraph('Maps') if graph else doc
    normal = parent.addNode('normalmap', 'Normal', 'vector3')
    normal.setInputValue('in', mx.Vector3(.8, .5, .9))
    if graph:
        output = parent.addOutput('Out', 'vector3')
        output.setConnectedNode(normal)
        shader.setConnectedOutput('normal', output)
    else:
        shader.setConnectedNode('normal', normal)
    params = load_materialx(doc, translate_standard_surface=True)['bsdf']
    np.testing.assert_allclose(params['geometry_normalmap']['value'], [.8, .5, .9])
    assert shader.getInput('normal').getConnectedNode().getName() == 'Normal'


def test_vector_image_is_data(variant_cuda_ad_rgb, tmp_path):
    import drjit as dr
    import mitsuba as mi

    doc, _, normal = _normal()
    image = doc.addNode('image', 'Image', 'vector3')
    file = image.setInputValue('file', 'normal.exr', 'filename')
    normal.setConnectedNode('in', image)
    normal.setInputValue('scale', 2.)
    pixels = np.zeros((4, 4, 3), dtype=np.float32)
    pixels[:2] = [.75, .5, 1.]
    mi.Bitmap(pixels).write(str(tmp_path / 'normal.exr'))
    props = load_materialx(doc, directory=tmp_path)['bsdf']
    field = mi.load_dict(props['geometry_normalmap'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f(.5, .75)
    v = .5 + .5 / math.sqrt(2)
    dr.assert_allclose(field.eval_3(si), [v, .5, v], atol=2e-6)
    si.uv = mi.Point2f(.5, .25)
    dr.assert_allclose(field.eval_3(si), [.5, .5, 1.], atol=2e-6)
    bsdf = mi.load_dict(props)
    assert mi.has_flag(bsdf.flags(), mi.BSDFFlags.NormalMapped)
    assert any(name.startswith('geometry_normalmap.') for name in mi.traverse(bsdf).keys())
    file.setColorSpace('srgb_texture')
    with pytest.raises(MaterialXError, match='raw data'):
        load_materialx(doc, directory=tmp_path)
