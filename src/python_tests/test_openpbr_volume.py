"""OpenPBR homogeneous transmission through a closed material boundary."""

import math

import numpy as np
import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx
from mitsuba.python.openpbr_volume import transmission_medium


def _material(depth, color=(.83, .4, .04), scatter=(0., 0., 0.)):
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Solid', 'surfaceshader')
    doc.addMaterialNode('Syrup', shader)
    shader.setInputValue('transmission_weight', 1.)
    shader.setInputValue('transmission_color', mx.Color3(*color), 'color3')
    shader.setInputValue('transmission_scatter', mx.Color3(*scatter), 'color3')
    shader.setInputValue('transmission_depth', depth)
    return doc, shader


def _rgb(value):
    return np.asarray(value['value'] if isinstance(value, dict) else [value] * 3)


def _coefficients(medium):
    sigma = _rgb(medium['sigma_t']) * medium['scale']
    return sigma, sigma * _rgb(medium['albedo'])


def test_transmission_depth_is_opt_in():
    doc, shader = _material(2.)
    with pytest.raises(MaterialXError, match='transmission_depth.*scene_units_per_meter'):
        load_materialx(doc)
    for scale in (0., -1., math.nan, math.inf):
        with pytest.raises(MaterialXError, match='scene_units_per_meter'):
            load_materialx(doc, scene_units_per_meter=scale)
    shader.setInputValue('geometry_opacity', .5)
    with pytest.raises(MaterialXError, match='geometry_opacity'):
        load_materialx(doc, scene_units_per_meter=1.)


@pytest.mark.parametrize('unit,value', [
    (None, 2.), ('centimeter', 2.), ('meter', .02), ('millimeter', 20.),
])
def test_beer_lambert_distance(unit, value):
    doc, shader = _material(value)
    if unit:
        port = shader.getInput('transmission_depth')
        port.setUnitType('distance')
        port.setUnit(unit)
    for units_per_meter in (1., 100.):
        props = load_materialx(doc, scene_units_per_meter=units_per_meter)
        assert props['bsdf']['transmission_color'] == 1.
        t, s = _coefficients(props['interior'])
        np.testing.assert_array_equal(s, [0.] * 3)
        np.testing.assert_allclose(np.exp(-t * .02 * units_per_meter),
                                   [.83, .4, .04], rtol=1e-6)


def test_honey_gray_shift():
    # ASWF MaterialX Examples/OpenPbr/open_pbr_honey.mtlx
    doc, shader = _material(2., scatter=(.9, .9, .9))
    shader.setInputValue('transmission_scatter_anisotropy', .375)
    props = load_materialx(doc, scene_units_per_meter=100.)
    m = props['interior']
    t, s = _coefficients(m)
    np.testing.assert_allclose(s, [.45] * 3, atol=1e-7)
    np.testing.assert_allclose(t - s, .5 * np.log(.83 / np.array([.83, .4, .04])),
                               atol=1e-7)
    assert m['phase'] == {'type': 'hg', 'g': .375}


def test_clear_and_zero_depth():
    assert transmission_medium(.1, (1., 1., 1.)) is None
    m = transmission_medium(2., (0., .5, 1.), (1., 0., 0.), -1.)
    t, s = _coefficients(m)
    np.testing.assert_allclose(t, -.5 * np.log([.001, .5, 1.]))
    np.testing.assert_allclose(s, [.5, 0., 0.])
    assert m['phase']['g'] == -.999
    doc, _ = _material(0., scatter=(.9, .9, .9))
    props = load_materialx(doc, scene_units_per_meter=1.)
    assert 'interior' not in props
    np.testing.assert_allclose(_rgb(props['bsdf']['transmission_color']), [.83, .4, .04])


@pytest.mark.parametrize('name,kind', [
    ('transmission_color', 'color3'), ('transmission_scatter', 'color3'),
    ('transmission_depth', 'float'), ('transmission_scatter_anisotropy', 'float'),
])
def test_spatial_volume_refused(name, kind):
    doc, shader = _material(1.)
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    u = doc.addNode('extract', 'U', 'float')
    u.setConnectedNode('in', uv)
    u.setInputValue('index', 0, 'integer')
    if kind == 'color3':
        c = doc.addNode('convert', 'C', 'color3')
        c.setConnectedNode('in', u)
        u = c
    shader.setConnectedNode(name, u)
    with pytest.raises(MaterialXError, match=name):
        load_materialx(doc, scene_units_per_meter=1.)


def test_honey_cuda_boundary(variant_cuda_ad_rgb):
    import drjit as dr
    import mitsuba as mi

    assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    doc, shader = _material(2., scatter=(.9, .9, .9))
    shader.setInputValue('transmission_scatter_anisotropy', .375)
    props = load_materialx(doc, scene_units_per_meter=100.)
    scene = mi.load_dict({'type': 'scene', 'integrator': {'type': 'volpath'},
                          'object': {'type': 'sphere', **props}})
    si = scene.ray_intersect(mi.Ray3f(mi.Point3f(0., 0., 3.), mi.Vector3f(0., 0., -1.)))
    assert dr.all(si.is_medium_transition())
    assert dr.all(si.target_medium(mi.Vector3f(0., 0., -1.)) != None)
    assert dr.all(si.target_medium(mi.Vector3f(0., 0., 1.)) == None)
