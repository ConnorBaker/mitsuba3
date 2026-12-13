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


def test_metal_edge_tint(variant_cuda_ad_rgb):
    """OpenPBR 1.1.1 removed specular_weight from metal color82."""
    import mitsuba as mi
    import drjit as dr
    ctx = mi.BSDFContext()
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.dp_du = mi.Vector3f(1., 0., 0.)
    si.wi = dr.normalize(mi.Vector3f(1., 0., .14))
    wo = mi.reflect(si.wi)

    def response(weight, tint):
        doc, shader = _material()
        shader.setInputValue('base_metalness', 1.)
        shader.setInputValue('specular_weight', weight)
        shader.setInputValue('specular_color', mx.Color3(*tint), 'color3')
        props = load_materialx(doc, 'Paint')
        bsdf = mi.load_dict(props['bsdf'])
        # The weight still scales the whole conductor lobe. In 1.1.1
        # it no longer multiplies F82 a second time. Separating the
        # two controls here also avoids assuming linear energy compensation.
        attributes = bsdf.fetch_attributes(si, True)
        dr.assert_allclose(attributes.metal_tint, mi.Color3f(*tint))
        dr.assert_allclose(attributes.metal_scale, weight)
        value = bsdf.eval(ctx, si, wo)
        return np.asarray(value, dtype=float)

    tinted = response(1., (.25, 1., .8))
    weaker = response(.2, (.25, 1., .8))
    assert np.all((weaker > 0.) & (weaker < tinted))
    assert np.isfinite(tinted).all() and np.all(tinted > 0.)
    assert not np.allclose(response(1., (1., 1., 1.)), tinted)


def test_thin_wall_is_not_a_solid(variant_cuda_ad_rgb):
    doc, shader = _material()
    shader.setInputValue('transmission_weight', 1.)
    shader.setInputValue('geometry_thin_walled', True)
    with pytest.raises(MaterialXError, match='geometry_thin_walled'):
        load_materialx(doc, 'Paint')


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
    import drjit as dr
    import mitsuba as mi

    doc, shader = _material()
    shader.setInputValue('emission_luminance', 100.0)
    shader.setInputValue('geometry_opacity', 0.5)
    shader.setInputValue('emission_color', mx.Color3(1, 0.5, 0.25), 'color3')
    with pytest.raises(MaterialXError, match='luminance_scale'):
        load_materialx(doc)
    props = load_materialx(doc, luminance_scale=0.25)
    assert props['emitter']['radiance']['value'] == [12.5, 6.25, 3.125]
    emitter = mi.load_dict(props['emitter'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0., 0., 1.)
    dr.assert_allclose(emitter.eval(si), mi.Color3f(12.5, 6.25, 3.125))
    si.wi = -si.wi
    dr.assert_allclose(emitter.eval(si), 0.)


@pytest.mark.parametrize('key', ['emission_luminance', 'emission_color'])
def test_negative_emission_constants(variant_cuda_ad_rgb, key):
    doc, shader = _material()
    shader.setInputValue('emission_luminance', -1. if key == 'emission_luminance' else 1.)
    if key == 'emission_color':
        shader.setInputValue(key, mx.Color3(-.5, 1., .5), 'color3')
    with pytest.raises(MaterialXError, match=key):
        load_materialx(doc, luminance_scale=1.)


def test_spatial_emission_and_presence(variant_cuda_ad_rgb):
    import drjit as dr
    import mitsuba as mi

    doc, shader = _material()
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    for index, name in enumerate(('geometry_opacity', 'emission_luminance')):
        t = doc.addNode('extract', name + '_uv', 'float')
        t.setConnectedNode('in', uv)
        t.setInputValue('index', index, 'integer')
        remap = doc.addNode('multiply', name + '_gain', 'float')
        remap.setConnectedNode('in1', t)
        remap.setInputValue('in2', 3.)
        shift = doc.addNode('subtract', name + '_shift', 'float')
        shift.setConnectedNode('in1', remap)
        shift.setInputValue('in2', 1.)
        shader.setConnectedNode(name, shift)
    shader.setInputValue('emission_color', mx.Color3(4., 1., .25), 'color3')
    props = load_materialx(doc, luminance_scale=2.)
    emitter = mi.load_dict(props['emitter'])
    bsdf = mi.load_dict(props['bsdf'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0., 0., 1.)
    for u, v in ((0., .75), (.5, .75), (.95, .95), (.95, .05)):
        si.uv = mi.Point2f(u, v)
        opacity = min(1., max(0., 3. * u - 1.))
        energy = 2. * opacity * max(0., 3. * v - 1.)
        dr.assert_allclose(bsdf.fetch_attributes(si, True).alpha, opacity, atol=1e-6)
        dr.assert_allclose(emitter.eval(si), mi.Color3f(4., 1., .25) * energy, atol=1e-5)


def _spatial_indices(category='open_pbr_surface'):
    doc, shader = _material(category)
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    u = doc.addNode('extract', 'U', 'float')
    u.setConnectedNode('in', uv)
    u.setInputValue('index', 0, 'integer')
    v = doc.addNode('extract', 'V', 'float')
    v.setConnectedNode('in', uv)
    v.setInputValue('index', 1, 'integer')
    ior = doc.addNode('add', 'Index', 'float')
    ior.setConnectedNode('in1', u)
    ior.setInputValue('in2', 1.)
    standard = category == 'standard_surface'
    shader.setConnectedNode('specular_IOR' if standard else 'specular_ior', ior)
    shader.setConnectedNode('specular' if standard else 'specular_weight', v)
    shader.setInputValue('transmission' if standard else 'transmission_weight', 1.)
    return doc


@pytest.mark.parametrize('origin', ['lower_left', 'upper_left'])
@pytest.mark.parametrize('category', ['open_pbr_surface', 'standard_surface'])
def test_materialx_ior_and_weight_map(variant_cuda_ad_rgb, origin, category, tmp_path):
    import drjit as dr
    import mitsuba as mi

    doc = _spatial_indices(category)
    path = _write(doc, tmp_path / 'variable.mtlx')
    params = load_materialx(path, uv_origin=origin,
                            translate_standard_surface=category == 'standard_surface')['bsdf']
    assert isinstance(params['specular_ior'], dict)
    assert isinstance(params['specular_weight'], dict)
    bsdf = mi.load_dict(params)
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0., 0., 1.)
    for u, v in ((.3, .25), (.4, .75), (0., .5), (.4, 0.)):
        si.uv = mi.Point2f(u, v)
        weight = v if origin == 'lower_left' else 1. - v
        amp = np.sqrt(weight) * u / (u + 2.)
        expected = float((1. + amp) / (1. - amp))
        dr.assert_allclose(bsdf.fetch_attributes(si, True).eta, expected, atol=2e-6)
        b, w = bsdf.sample(mi.BSDFContext(), si, .8, [.12, .43])
        dr.assert_allclose(b.eta, expected, atol=2e-6)
        assert dr.all((b.pdf > 0.) & (w[0] > 0.))


def test_invalid_specular_index(variant_cuda_ad_rgb):
    doc, shader = _material()
    shader.setInputValue('specular_ior', 0.)
    with pytest.raises(MaterialXError, match='specular_ior'):
        load_materialx(doc)
    shader.setInputValue('specular_weight', 0.)
    assert load_materialx(doc)['bsdf']['specular_ior'] == 1.


def test_translate_separate_graphs_with_same_local_node_name(variant_cuda_ad_rgb):
    doc, shader = _material('standard_surface')
    for graph, key, value in [('Index', 'specular_IOR', 1.61), ('Weight', 'specular', .76)]:
        scope = doc.addNodeGraph(graph)
        node = scope.addNode('constant', 'Same', 'float')
        node.setInputValue('value', value)
        out = scope.addOutput('out', 'float')
        out.setConnectedNode(node)
        shader.setConnectedOutput(key, out)
    before = mx.writeToXmlString(doc)
    surface = load_materialx(doc, translate_standard_surface=True)['bsdf']
    assert surface['specular_ior'] == pytest.approx(1.61)
    assert surface['specular_weight'] == pytest.approx(.76)
    assert mx.writeToXmlString(doc) == before


def test_direct_grayscale_opacity(variant_cuda_ad_rgb):
    import drjit as dr
    import mitsuba as mi

    doc = _spatial_indices('standard_surface')
    gray = doc.addNode('convert', 'Gray', 'color3')
    gray.setConnectedNode('in', doc.getNode('V'))
    doc.getNode('Surface').setConnectedNode('opacity', gray)
    params = load_materialx(doc, translate_standard_surface=True)['bsdf']
    bsdf = mi.load_dict(params)
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f(.6, .4)
    dr.assert_allclose(bsdf.fetch_attributes(si, True).alpha, .4)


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
