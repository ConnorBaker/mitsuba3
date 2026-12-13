"""MaterialX look selection must use native material assignment semantics."""

import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx


def _document():
    doc = mx.createDocument()
    for name, weight in [('Paint', .25), ('Trim', .75)]:
        surface = doc.addNode('open_pbr_surface', name + 'Surface', 'surfaceshader')
        surface.setInputValue('base_weight', weight)
        doc.addMaterialNode(name, surface)
    look = doc.addLook('Day')
    look.addMaterialAssign('BodyPaint', 'Paint').setGeom('/Body')
    collection = doc.addCollection('Bright')
    collection.setIncludeGeom('/Trim')
    collection.setExcludeGeom('/Trim/Hidden')
    look.addMaterialAssign('Chrome', 'Trim').setCollection(collection)
    return doc, look


def test_collections_and_geometry_paths(variant_cuda_ad_rgb):
    doc, look = _document()
    before = mx.writeToXmlString(doc)
    paint = load_materialx(doc, geometry='/Body/Panel')
    trim = load_materialx(doc, geometry='/Trim/Outer', look='Day')
    assert paint == load_materialx(doc, 'Paint')
    assert trim == load_materialx(doc, 'Trim')
    with pytest.raises(MaterialXError, match='one material binding'):
        load_materialx(doc, geometry='/Trim/Hidden/Plate')
    assert mx.writeToXmlString(doc) == before


def test_inherited_assignment(variant_cuda_ad_rgb):
    doc, day = _document()
    night = doc.addLook('Night')
    night.setInheritsFrom(day)
    alternate = doc.addLook('Other')
    alternate.addMaterialAssign('BodyTrim', 'Trim').setGeom('/Body')
    assert load_materialx(doc, geometry='/Body', look='Night') == load_materialx(doc, 'Paint')
    assert load_materialx(doc, geometry='/Body', look='Other') == load_materialx(doc, 'Trim')
    with pytest.raises(MaterialXError, match='one MaterialX look'):
        load_materialx(doc, geometry='/Body')


@pytest.mark.parametrize('args,error', [
    ({}, 'exactly one surface material'),
    ({'material': 'Paint', 'geometry': '/Body'}, 'or by geometry'),
    ({'geometry': ''}, 'one nonempty'),
    ({'geometry': '/Body,/Trim'}, 'one nonempty'),
    ({'look': 'Day'}, 'requires a geometry'),
    ({'look': 'Missing', 'geometry': '/Body'}, 'one MaterialX look'),
    ({'geometry': '/Other'}, 'one material binding'),
    ({'geometry': '/Body'}, 'one material binding'),
])
def test_no_implicit_choice(variant_cuda_ad_rgb, args, error):
    doc, look = _document()
    look.addMaterialAssign('Extra', 'Trim').setGeom('/Body')
    with pytest.raises(MaterialXError, match=error):
        load_materialx(doc, **args)


def test_variant_override_refused(variant_cuda_ad_rgb):
    doc, look = _document()
    doc.addVariantSet('Colors').addVariant('Night')
    assignment = look.addVariantAssign('Override')
    assignment.setVariantSetString('Colors')
    assignment.setVariantString('Night')
    with pytest.raises(MaterialXError, match='Variant assignments'):
        load_materialx(doc, geometry='/Body', look='Day')
