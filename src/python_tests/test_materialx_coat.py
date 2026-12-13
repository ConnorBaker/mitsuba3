"""MaterialX 1.39.4 opaque coat controls on OpenPBR and translated Standard Surface."""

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
    ('fuzz_weight', .3, 'Fuzz'),
    ('coat_ior', .75, 'coat_ior'),
    ('emission_luminance', 1., 'attenuation of emission'),
])
def test_unsupported_layer_combinations(key, value, message):
    doc, shader = _paint()
    shader.setInputValue(key, value)
    with pytest.raises(MaterialXError, match=message):
        load_materialx(doc, layer_model='openpbr_coat')
