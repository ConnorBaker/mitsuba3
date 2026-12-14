"""Test filename resolution on the host without sampling a bitmap."""

import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')
    return path


def _document(path, body, prefix=''):
    return _write(path,
        '<materialx version="1.39" xmlns:xi="http://www.w3.org/2001/XInclude"'
        f'{prefix}>{body}</materialx>')


def _paint(path, image_node, surface='open_pbr_surface'):
    _document(path, f'''
        <{image_node} name="Albedo" type="color3">
            <input name="file" type="filename" value="color.exr"/>
        </{image_node}>
        <{surface} name="Surface" type="surfaceshader">
            <input name="base_color" type="color3" nodename="Albedo"/>
        </{surface}>
        <surfacematerial name="Paint" type="material">
            <input name="surfaceshader" type="surfaceshader" nodename="Surface"/>
        </surfacematerial>
    ''', ' fileprefix="images/"')


@pytest.mark.parametrize('image_node', ['image', 'tiledimage'])
def test_nested_include_resolves_its_own_image(tmp_path, image_node):
    primary = _document(tmp_path / 'root.mtlx', '<xi:include href="library/library.mtlx"/>')
    _document(tmp_path / 'library/library.mtlx', '<xi:include href="paint/asset.mtlx"/>')
    _paint(tmp_path / 'library/paint/asset.mtlx', image_node)
    _write(tmp_path / 'images/color.exr', 'root collision')
    _write(tmp_path / 'library/images/color.exr', 'outer include collision')
    expected = _write(tmp_path / 'library/paint/images/color.exr', 'nested image')

    params = load_materialx(primary, uv_origin='upper_left')['bsdf']
    assert params['base_color']['filename'] == str(expected)

    expected.unlink()
    with pytest.raises(MaterialXError, match='Missing image'):
        load_materialx(primary, uv_origin='upper_left')


def test_nested_include_prefers_its_sibling_document(tmp_path):
    primary = _document(tmp_path / 'root.mtlx', '<xi:include href="library/outer.mtlx"/>')
    _document(tmp_path / 'library/outer.mtlx', '<xi:include href="inner/paint.mtlx"/>')
    _document(tmp_path / 'library/inner/paint.mtlx', '<xi:include href="shading.mtlx"/>')
    _document(tmp_path / 'library/shading.mtlx', '<constant name="Wrong" type="float"/>')
    _paint(tmp_path / 'library/inner/shading.mtlx', 'image')
    expected = _write(tmp_path / 'library/inner/images/color.exr', 'sibling image')
    params = load_materialx(primary, uv_origin='upper_left')['bsdf']
    assert params['base_color']['filename'] == str(expected)


def test_explicit_directory_overrides_a_primary_document(tmp_path):
    primary = tmp_path / 'root.mtlx'
    _paint(primary, 'tiledimage')
    expected = _write(tmp_path / 'elsewhere/images/color.exr', 'selected image')
    params = load_materialx(primary, directory=tmp_path / 'elsewhere',
                           uv_origin='upper_left')['bsdf']
    assert params['base_color']['filename'] == str(expected)


def test_included_image_survives_standard_surface_translation(tmp_path):
    primary = _document(tmp_path / 'root.mtlx', '<xi:include href="assets/paint.mtlx"/>')
    _paint(tmp_path / 'assets/paint.mtlx', 'image', 'standard_surface')
    _write(tmp_path / 'images/color.exr', 'root collision')
    expected = _write(tmp_path / 'assets/images/color.exr', 'included image')
    params = load_materialx(primary, translate_standard_surface=True,
                           uv_origin='upper_left')['bsdf']
    assert params['base_color']['in0']['filename'] == str(expected)


def test_preloaded_import_refuses_ambiguous_source(tmp_path):
    primary = _document(tmp_path / 'root.mtlx', '<xi:include href="assets/paint.mtlx"/>')
    _paint(tmp_path / 'assets/paint.mtlx', 'image')
    _write(tmp_path / 'images/color.exr', 'root collision')
    doc = mx.createDocument()
    mx.readFromXmlFile(doc, str(primary))
    original = mx.writeToXmlString(doc)
    with pytest.raises(MaterialXError, match='needs the root MaterialX file'):
        load_materialx(doc, uv_origin='upper_left')
    assert mx.writeToXmlString(doc) == original


def test_alias_to_ancestor_refused(tmp_path):
    primary = _document(tmp_path / 'root.mtlx', '<xi:include href="library/outer.mtlx"/>')
    _document(tmp_path / 'library/outer.mtlx', '<xi:include href="../root.mtlx"/>')
    with pytest.raises(MaterialXError, match='XInclude cycle'):
        load_materialx(primary)
