"""MaterialX integration, requiring the optional native 1.39 Python library."""


import numpy as np
import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx


def _material(category='open_pbr_surface'):
    doc = mx.createDocument()
    shader = doc.addNode(category, 'Surface', 'surfaceshader')
    doc.addMaterialNode('Paint', shader)
    return doc, shader


def _write(doc, path):
    mx.writeToXmlFile(doc, str(path))
    return path


def test_validated_graph(variant_cuda_ad_rgb, tmp_path):
    import mitsuba as mi
    doc, shader = _material()
    graph = doc.addNodeGraph('Pattern')
    checker = graph.addNode('constant', 'red', 'color3')
    checker.setInputValue('value', mx.Color3(1, 0, 0), 'color3')
    tint = graph.addNode('mix', 'tint', 'color3')
    tint.setConnectedNode('fg', checker)
    tint.setInputValue('bg', mx.Color3(0, 1, 0), 'color3')
    tint.setInputValue('mix', 0.25)
    output = graph.addOutput('out', 'color3')
    output.setConnectedNode(tint)
    shader.setConnectedOutput('base_color', output)
    shader.setInputValue('base_weight', 0.5)
    shader.setInputValue('specular_weight', 0.0)
    path = _write(doc, tmp_path / 'paint.mtlx')
    props = load_materialx(path, 'Paint')
    assert props['bsdf']['base_color']['value'] == [0.25, 0.75, 0]
    assert mi.load_dict({'type': 'rectangle', **props}).bsdf() is not None


def test_standard_surface_translation_is_opt_in(variant_cuda_ad_rgb):
    doc, shader = _material('standard_surface')
    shader.setInputValue('base', 0.25)
    shader.setInputValue('base_color', mx.Color3(0.7, 0.1, 0.2), 'color3')
    with pytest.raises(MaterialXError, match='translate_standard_surface'):
        load_materialx(doc)
    result = load_materialx(doc, translate_standard_surface=True)
    assert result['bsdf']['base_weight'] == pytest.approx(0.25)
    assert shader.getCategory() == 'standard_surface'
    shader.setInputValue('opacity', mx.Color3(0.1, 0.2, 1), 'color3')
    with pytest.raises(MaterialXError, match='opacity'):
        load_materialx(doc, translate_standard_surface=True)


def test_document_relative_textures(variant_cuda_ad_rgb, tmp_path, monkeypatch):
    import mitsuba as mi
    file = tmp_path / 'texture.exr'
    image = np.full((4, 4, 3), [0.1, 0.2, 0.4], dtype=np.float32)
    image[:2, :, :] = [.4, .8, .1]
    mi.Bitmap(image).write(str(file))
    doc, shader = _material()
    tex = doc.addNode('image', 'Albedo', 'color3')
    tex.setInputValue('file', file.name, 'filename')
    tex.setColorSpace('lin_rec709')
    scaled = doc.addNode('multiply', 'Gain', 'color3')
    scaled.setConnectedNode('in1', tex)
    scaled.setInputValue('in2', 0.5)
    shader.setConnectedNode('base_color', scaled)
    path = _write(doc, tmp_path / 'surface.mtlx')
    monkeypatch.chdir(tmp_path.parent)
    props = load_materialx(path)['bsdf']
    field = mi.load_dict(props['base_color'])
    si = mi.SurfaceInteraction3f()
    si.uv = [0.5, 0.25]
    np.testing.assert_allclose(np.array(field.eval(si)).reshape(3),
                               [0.05, 0.1, 0.2], atol=1e-5)
    flipped = load_materialx(path, uv_origin='upper_left')['bsdf']
    field = mi.load_dict(flipped['base_color'])
    np.testing.assert_allclose(np.array(field.eval(si)).reshape(3),
                               [0.2, 0.4, 0.05], atol=1e-5)
    assert mi.load_dict(props) is not None


def test_emission_scale_and_opacity(variant_cuda_ad_rgb):
    doc, shader = _material()
    shader.setInputValue('emission_luminance', 100.0)
    shader.setInputValue('geometry_opacity', 0.5)
    shader.setInputValue('emission_color', mx.Color3(1, 0.5, 0.25), 'color3')
    with pytest.raises(MaterialXError, match='luminance_scale'):
        load_materialx(doc)
    props = load_materialx(doc, luminance_scale=0.25)
    assert props['emitter']['radiance']['value'] == [12.5, 6.25, 3.125]


def test_ambiguous_or_unsupported_graph(variant_cuda_ad_rgb):
    doc, shader = _material()
    doc.addMaterialNode('Paint2', shader)
    with pytest.raises(MaterialXError, match='exactly one'):
        load_materialx(doc)
    shader.setInputValue('transmission_depth', 0.1)
    with pytest.raises(MaterialXError, match='transmission_depth'):
        load_materialx(doc, 'Paint')
    shader.removeInput('transmission_depth')
    shader.setInputValue('base_color', 0.4)
    with pytest.raises(MaterialXError):
        load_materialx(doc, 'Paint')
