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


def test_ordered_assignment(variant_cuda_ad_rgb):
    doc, day = _document()
    night = doc.addLook('Night')
    night.setInheritsFrom(day)
    night.addMaterialAssign('Overall', 'Trim').setGeom('/Body')
    night.addMaterialAssign('Detail', 'Paint').setGeom('/Body/Handle')
    # The explicit look applies base assignments first, then local
    # assignments in file order. This also exercises nested inheritance.
    late = doc.addLook('Late')
    late.setInheritsFrom(night)
    before = mx.writeToXmlString(doc)
    assert load_materialx(doc, geometry='/Body', look='Day') == load_materialx(doc, 'Paint')
    assert load_materialx(doc, geometry='/Body', look='Night') == load_materialx(doc, 'Trim')
    assert load_materialx(doc, geometry='/Body/Handle', look='Late') == load_materialx(doc, 'Paint')
    assert mx.writeToXmlString(doc) == before


def test_nonexclusive_stack(variant_cuda_ad_rgb):
    doc, day = _document()
    last = day.addMaterialAssign('Last', 'Trim')
    last.setGeom('/Body')
    last.setExclusive(False)
    with pytest.raises(MaterialXError, match='Nonexclusive'):
        load_materialx(doc, geometry='/Body', look='Day')
    last.setExclusive(True)
    assert load_materialx(doc, geometry='/Body', look='Day') == load_materialx(doc, 'Trim')


def test_named_group(variant_cuda_ad_rgb):
    doc, _ = _document()
    doc.addLook('Dusk').addMaterialAssign('Foil', 'Trim').setGeom('/Body')
    g = doc.addLookGroup('Lighting')
    g.setLooks('Day, Dusk')
    doc.addLookGroup('Asset').setLooks('Lighting')
    with pytest.raises(MaterialXError, match='one declared look'):
        load_materialx(doc, geometry='/Body', look='Asset')
    g.setAttribute('default', 'Day')
    assert load_materialx(doc, geometry='/Body', look='Asset') == load_materialx(doc, 'Paint')
    g.setActiveLook('Dusk')
    assert load_materialx(doc, geometry='/Body', look='Asset') == load_materialx(doc, 'Trim')
    g.setActiveLook('Missing')
    with pytest.raises(MaterialXError, match='one declared look'):
        load_materialx(doc, geometry='/Body', look='Asset')


def test_recursive_group(variant_cuda_ad_rgb):
    doc, _ = _document()
    doc.addLookGroup('First').setLooks('Second')
    doc.addLookGroup('Second').setLooks('First')
    with pytest.raises(MaterialXError, match='Cyclic'):
        load_materialx(doc, geometry='/Body', look='First')


def _texture_doc(tmp_path):
    doc, day = _document()
    day.addMaterialAssign('Doors', 'Paint').setGeom('/Doors')
    doc.setFilePrefix('maps/')
    image = doc.addNode('image', 'Albedo', 'color3')
    color = doc.getNode('PaintSurface').addInput('base_color', 'color3')
    color.setConnectedNode(image)
    # Only resource selection is tested here. Decoding is exercised
    # separately by test_materialx_uv and the Blender XML test.
    directory = tmp_path / 'maps'
    directory.mkdir()
    for name in ('body.exr', 'doors.exr', 'fallback.exr'):
        (directory / name).touch()
    return doc, image.addInput('file', 'filename')


def _texture(doc, tmp_path, geom):
    params = load_materialx(doc, geometry=geom, look='Day', directory=tmp_path)
    return params['bsdf']['base_color']['filename']


def test_geominfo_tokens(variant_cuda_ad_rgb, tmp_path):
    doc, file = _texture_doc(tmp_path)
    file.setValueString('<part>.exr')
    info = doc.addGeomInfo('body', '/Body')
    info.addToken('part').setValueString('body')
    doors = doc.addCollection('Panels')
    doors.setIncludeGeom('/Doors')
    doors.setExcludeGeom('/Doors/Inner')
    details = doc.addGeomInfo('details')
    details.removeAttribute('geom')
    details.setCollection(doors)
    details.addToken('part').setValueString('doors')
    assert _texture(doc, tmp_path, '/Body/Arm') == str(tmp_path / 'maps/body.exr')
    assert _texture(doc, tmp_path, '/Doors/Outer') == str(tmp_path / 'maps/doors.exr')
    with pytest.raises(MaterialXError, match='Unresolved MaterialX filename token'):
        _texture(doc, tmp_path, '/Doors/Inner')
    other = doc.addGeomInfo('Duplicate', '/Body/Arm')
    other.addToken('part').setValueString('doors')
    with pytest.raises(MaterialXError, match='Conflicting GeomInfo'):
        _texture(doc, tmp_path, '/Body/Arm')


def test_uniform_filename(variant_cuda_ad_rgb, tmp_path):
    doc, file = _texture_doc(tmp_path)
    node = doc.addNode('geompropvalueuniform', 'Picker', 'filename')
    node.setInputValue('geomprop', 'albedo')
    node.addInput('default', 'filename').setValueString('fallback.exr')
    file.setConnectedNode(node)
    info = doc.addGeomInfo('body', '/Body')
    prop = info.addGeomProp('albedo')
    prop.setType('filename')
    prop.setValueString('body.exr')
    assert _texture(doc, tmp_path, '/Body/Arm') == str(tmp_path / 'maps/body.exr')
    assert _texture(doc, tmp_path, '/Doors') == str(tmp_path / 'maps/fallback.exr')
    with pytest.raises(MaterialXError, match='geometry path'):
        load_materialx(doc, 'Paint', directory=tmp_path)
