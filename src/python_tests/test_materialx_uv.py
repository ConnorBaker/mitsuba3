"""Library-backed MaterialX UV placement and image addressing."""

import math

import numpy as np
import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, _Graph, _shader, load_materialx


def _material(image='image'):
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Surface', 'surfaceshader')
    doc.addMaterialNode('Paint', shader)
    tex = doc.addNode(image, 'Albedo', 'color3')
    tex.setInputValue('file', 'albedo.exr', 'filename')
    tex.setColorSpace('lin_rec709')
    shader.setConnectedNode('base_color', tex)
    return doc, tex


@pytest.mark.parametrize('order,expected', [(0, (-.575, .9)), (1, (.225, .325))])
@pytest.mark.parametrize('radians', [True, False])
def test_place2d_uses_library_operation_order(tmp_path, order, expected, radians):
    doc, tex = _material()
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    transform = doc.addNode('place2d', 'Transform', 'vector2')
    transform.setConnectedNode('texcoord', uv)
    transform.setInputValue('operationorder', order)
    transform.setInputValue('scale', mx.Vector2(2., 4.))
    transform.setInputValue('offset', mx.Vector2(1., .25))
    transform.setInputValue('pivot', mx.Vector2(.5, .5))
    angle = transform.setInputValue('rotate', math.pi / 2 if radians else 90.)
    if radians:
        angle.setUnitType('angle')
        angle.setUnit('radian')
    tex.setConnectedNode('texcoord', transform)
    path = tmp_path / 'uv.mtlx'
    mx.writeToXmlFile(doc, str(path))
    copied, _, _ = _shader(path, None, False)
    assert copied.getNode('Transform') is None
    assert doc.getNode('Transform').getCategory() == 'place2d'
    for origin, v in [('lower_left', .2), ('upper_left', .8)]:
        matrix = _Graph(tmp_path, origin)._image_matrix(copied.getNode('Albedo'))
        point = matrix @ [.8, v, 0., 1.]
        np.testing.assert_allclose(point[:2], expected, atol=2e-6)


def test_tiledimage_uses_library_units(tmp_path):
    doc, tex = _material('tiledimage')
    tex.setInputValue('uvtiling', mx.Vector2(2., 2.))
    tex.setInputValue('uvoffset', mx.Vector2(.5, .25))
    for name, value, unit in [('realworldimagesize', (100., 200.), 'centimeter'),
                               ('realworldtilesize', (2., 1.), 'meter')]:
        port = tex.setInputValue(name, mx.Vector2(*value))
        port.setUnitType('distance')
        port.setUnit(unit)
    copied, shader, _ = _shader(doc, None, False)
    expanded = shader.getInput('base_color').getConnectedNode()
    assert expanded.getCategory() == 'image'
    assert tex.getCategory() == 'tiledimage'
    matrix = _Graph(tmp_path, 'lower_left')._image_matrix(expanded)
    point = matrix @ [.34375, .25, 0., 1.]
    np.testing.assert_allclose(point[:2], (.375, .875), atol=1e-6)


@pytest.mark.parametrize('op', ['secondary', 'varying', 'singular'])
def test_explicit_uv_limits(tmp_path, op):
    doc, tex = _material()
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    if op == 'secondary':
        uv.setInputValue('index', 2)
        tex.setConnectedNode('texcoord', uv)
    else:
        node = doc.addNode('multiply', 'Multiply', 'vector2')
        node.setConnectedNode('in1', uv)
        if op == 'varying':
            node.setConnectedNode('in2', uv)
        else:
            node.setInputValue('in2', mx.Vector2(1., 0.))
        tex.setConnectedNode('texcoord', node)
    copied, _, _ = _shader(doc, None, False)
    with pytest.raises(MaterialXError, match='primary UVs|singular UV'):
        _Graph(tmp_path, 'lower_left')._image_matrix(copied.getNode('Albedo'))


@pytest.mark.parametrize('origin,v', [('lower_left', .25), ('upper_left', .75)])
def test_tiled_field_reads_correct_pixel(variant_cuda_ad_rgb, tmp_path, origin, v):
    import mitsuba as mi

    pixels = np.zeros((4, 4, 3), dtype=np.float32)
    pixels[3, 1] = [.2, .45, .9]
    mi.Bitmap(pixels).write(str(tmp_path / 'albedo.exr'))
    doc, tex = _material('tiledimage')
    tex.setInputValue('uvtiling', mx.Vector2(2., 2.))
    tex.setInputValue('uvoffset', mx.Vector2(.5, .25))
    tex.setInputValue('realworldimagesize', mx.Vector2(1., 2.))
    tex.setInputValue('realworldtilesize', mx.Vector2(2., 1.))
    props = load_materialx(doc, directory=tmp_path, uv_origin=origin)['bsdf']
    field = mi.load_dict(props['base_color'])
    si = mi.SurfaceInteraction3f()
    si.uv = [.34375, v]
    np.testing.assert_allclose(np.array(field.eval(si)).reshape(3), pixels[3, 1], atol=1e-5)
