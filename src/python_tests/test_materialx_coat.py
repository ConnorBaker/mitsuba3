"""MaterialX coat and fuzz controls on OpenPBR and translated Standard Surface."""

import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx


def _paint(category='open_pbr_surface'):
    doc = mx.createDocument()
    shader = doc.addNode(category, 'Coating', 'surfaceshader')
    doc.addMaterialNode('Paint', shader)
    if category == 'open_pbr_surface':
        shader.setInputValue('coat_weight', .7)
        shader.setInputValue('coat_roughness_anisotropy', .45)
        shader.setInputValue('coat_darkening', .2)
    else:
        shader.setInputValue('coat', .7)
        shader.setInputValue('coat_anisotropy', .45)
    shader.setInputValue('coat_IOR' if category == 'standard_surface' else 'coat_ior', 1.6)
    shader.setInputValue('coat_roughness', .32)
    return doc, shader


@pytest.mark.parametrize('standard', [False, True])
def test_opaque_coat_mapping(standard):
    category = 'standard_surface' if standard else 'open_pbr_surface'
    doc, shader = _paint(category)
    allow = {'translate_standard_surface': standard}
    with pytest.raises(MaterialXError, match='layer_model'):
        load_materialx(doc, **allow)
    with pytest.raises(MaterialXError, match='coat_roughness_anisotropy'):
        load_materialx(doc, layer_model='cycles', **allow)
    result = load_materialx(doc, layer_model='openpbr_coat', **allow)['bsdf']
    assert result['type'] == 'open_pbr_surface'
    assert result['layer_model'] == 'openpbr_coat'
    assert result['coat_weight'] == pytest.approx(.7)
    assert result['coat_roughness'] == pytest.approx(.32)
    assert result['coat_roughness_anisotropy'] == pytest.approx(.45)
    assert result['coat_darkening'] == pytest.approx(0. if standard else .2)
    assert result['coat_ior'] == pytest.approx(1.6)
    assert shader.getCategory() == category


@pytest.mark.parametrize('key,value,message', [
    ('transmission_weight', .1, 'opaque'),
    ('coat_ior', .75, 'coat_ior'),
    ('emission_luminance', 1., 'attenuation of emission'),
])
def test_unsupported_layer_combinations(key, value, message):
    doc, shader = _paint()
    shader.setInputValue(key, value)
    with pytest.raises(MaterialXError, match=message):
        load_materialx(doc, layer_model='openpbr_coat')


def test_velvet_and_coated_fuzz():
    doc, shader = _paint()
    shader.setInputValue('fuzz_weight', .75)
    shader.setInputValue('fuzz_roughness', .35)
    shader.setInputValue('fuzz_color', mx.Color3(.15, .6, .5))
    for coat in (0., .7):
        shader.setInputValue('coat_weight', coat)
        with pytest.raises(MaterialXError, match='Fuzz.*layer_model'):
            load_materialx(doc)
        bsdf = load_materialx(doc, layer_model='openpbr_coat')['bsdf']
        assert bsdf['layer_model'] == 'openpbr_coat'
        assert bsdf['coat_weight'] == pytest.approx(coat)
        assert bsdf['fuzz_weight'] == pytest.approx(.75)
        assert bsdf['fuzz_roughness'] == pytest.approx(.35)
        assert bsdf['fuzz_color']['value'] == pytest.approx([.15, .6, .5])
    shader.setInputValue('coat_weight', 0.)
    shader.setInputValue('transmission_weight', .2)
    with pytest.raises(MaterialXError, match='opaque'):
        load_materialx(doc, layer_model='openpbr_coat')


@pytest.mark.parametrize('layers', ['cycles', 'openpbr_coat'])
def test_layered_emission(layers):
    doc, shader = _paint()
    shader.setInputValue('coat_weight', 0. if layers == 'openpbr_coat' else .8)
    shader.setInputValue('coat_roughness_anisotropy', 0.)
    shader.setInputValue('coat_darkening', 1.)
    shader.setInputValue('fuzz_weight', .7)
    shader.setInputValue('fuzz_color', mx.Color3(.5, .7, .3))
    shader.setInputValue('geometry_opacity', .5)
    shader.setInputValue('emission_color', mx.Color3(1., .5, .2))
    shader.setInputValue('emission_luminance', 12.)
    args = {'layer_model': layers, 'luminance_scale': 2.}
    result = load_materialx(doc, **args)
    field = result['emitter']['radiance']
    assert not result['emitter']['twosided']
    assert field['type'] == 'blender_layered_emission'
    assert field['radiance']['value'] == pytest.approx((12., 6., 2.4))
    assert field['sheen'] == result['bsdf']['fuzz_weight']
    assert field['sheen_roughness'] == .5
    if layers == 'openpbr_coat':
        assert field['openpbr_fuzz']
        assert 'sheen_tint' not in field and 'clearcoat' not in field
    else:
        assert field['sheen_tint'] == result['bsdf']['fuzz_color']
        assert field['clearcoat'] == result['bsdf']['coat_weight']
        assert field['clearcoat_roughness'] == result['bsdf']['coat_roughness']
        assert field['clearcoat_ior'] == result['bsdf']['coat_ior']
    mapped = doc.addNode('normalmap', 'Mapped', 'vector3')
    mapped.setInputValue('in', mx.Vector3(.7, .5, .8))
    shader.setConnectedNode('geometry_normal', mapped)
    with pytest.raises(MaterialXError, match='mapped layer normals'):
        load_materialx(doc, **args)


def test_spatial_fuzz():
    doc, shader = _paint()
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    u = doc.addNode('extract', 'U', 'float')
    u.setConnectedNode('in', uv)
    u.setInputValue('index', 0, 'integer')
    shader.setConnectedNode('fuzz_weight', u)
    bsdf = load_materialx(doc, layer_model='openpbr_coat')['bsdf']
    assert bsdf['fuzz_weight']['type'] == 'math'
    for name, x in [('geometry_normal', .8), ('geometry_coat_normal', .2)]:
        normal = doc.addNode('normalmap', name, 'vector3')
        normal.setInputValue('in', mx.Vector3(x, .5, .9))
        shader.setConnectedNode(name, normal)
    bsdf = load_materialx(doc, layer_model='openpbr_coat')['bsdf']
    for name, x in [('geometry_normal', .8), ('geometry_coat_normal', .2)]:
        assert bsdf[name+'map']['value'] == pytest.approx([x, .5, .9])
