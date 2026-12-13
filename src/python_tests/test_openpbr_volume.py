"""OpenPBR homogeneous media inside a closed dielectric boundary."""

import math

import numpy as np
import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx
from mitsuba.python.openpbr_volume import subsurface_medium, transmission_medium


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


def _ketchup():
    # MaterialX Examples/OpenPbr/open_pbr_ketchup, with deliberately
    # different base color to catch accidental reuse for the interior.
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Ketchup', 'surfaceshader')
    doc.addMaterialNode('Sauce', shader)
    shader.setInputValue('subsurface_weight', 1.)
    shader.setInputValue('base_color', mx.Color3(.7, .5, .3))
    shader.setInputValue('subsurface_color', mx.Color3(.164, .006, .002))
    shader.setInputValue('subsurface_radius_scale', mx.Color3(.476, .058, .039))
    shader.setInputValue('specular_ior', 1.3)
    return doc, shader


def _load_sss(doc, units=1.):
    return load_materialx(doc, scene_units_per_meter=units, subsurface_model='van_de_hulst')


def _observed(albedo, g):
    s = np.sqrt((1. - albedo) / (1. - g * albedo))
    return (1. - s) * (1. - .139 * s) / (1. + 1.17 * s)


@pytest.mark.parametrize('g', [-1., -.6, 0., .45, 1.])
def test_subsurface_coefficient_inverse(g):
    doc, shader = _ketchup()
    shader.setInputValue('subsurface_scatter_anisotropy', g)
    props = _load_sss(doc)
    bsdf, interior = props['bsdf'], props['interior']
    assert bsdf['transmission_weight'] == bsdf['transmission_color'] == 1.
    assert bsdf['specular_ior'] == pytest.approx(1.3)
    sigma_t, sigma_s = _coefficients(interior)
    np.testing.assert_allclose(1. / sigma_t, [.00476, .00058, .00039], rtol=1e-6)
    g = max(-.999, min(.999, g))
    if g:
        assert interior['phase']['type'] == 'hg'
        assert interior['phase']['g'] == pytest.approx(g)
    else:
        assert 'phase' not in interior
    np.testing.assert_allclose(_observed(sigma_s / sigma_t, g), [.164, .006, .002],
                               atol=1e-7)


def test_subsurface_units_and_colors():
    doc, shader = _ketchup()
    shader.setInputValue('subsurface_radius', 5.)
    port = shader.getInput('subsurface_radius')
    port.setUnitType('distance')
    port.setUnit('millimeter')
    shader.setInputValue('subsurface_color', mx.Color3(0., .5, 1.))
    shader.getInput('subsurface_color').setColorSpace('srgb_texture')
    medium = _load_sss(doc, 100.)['interior']
    sigma_t, sigma_s = _coefficients(medium)
    np.testing.assert_allclose(1. / sigma_t, [.238, .029, .0195], rtol=1e-6)
    np.testing.assert_allclose(_observed(sigma_s / sigma_t, 0.), [0., .21404114, 1.], atol=1e-7)
    # Preserve exact black and white as the HG asymmetry approaches unity.
    m = subsurface_medium(1., (1., 1., 1.), (0., .5, 1.), .999)
    assert _rgb(m['albedo'])[0] == 0.
    assert _rgb(m['albedo'])[2] == 1.


@pytest.mark.parametrize('name,value', [
    ('subsurface_weight', .9), ('base_metalness', .1), ('transmission_weight', .2),
    ('geometry_opacity', .7), ('subsurface_radius', 0.),
    ('subsurface_radius_scale', mx.Color3(1., 0., 1.)),
])
def test_subsurface_bounds(name, value):
    doc, shader = _ketchup()
    shader.setInputValue(name, value)
    with pytest.raises(MaterialXError, match=name):
        _load_sss(doc)


def test_subsurface_opt_in_and_uniformity():
    doc, shader = _ketchup()
    with pytest.raises(MaterialXError, match='subsurface_weight'):
        load_materialx(doc, scene_units_per_meter=1.)
    with pytest.raises(MaterialXError, match='subsurface_model'):
        load_materialx(doc, subsurface_model='cycles')
    with pytest.raises(MaterialXError, match='scene_units_per_meter'):
        _load_sss(doc, None)
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    u = doc.addNode('extract', 'U', 'float')
    u.setConnectedNode('in', uv)
    u.setInputValue('index', 0, 'integer')
    shader.removeInput('subsurface_radius_scale')
    scale = doc.addNode('convert', 'Scale', 'color3')
    scale.setConnectedNode('in', u)
    shader.setConnectedNode('subsurface_radius_scale', scale)
    with pytest.raises(MaterialXError, match='subsurface_radius_scale'):
        _load_sss(doc)


def test_cuda_subsurface_white_furnace(variant_cuda_ad_rgb):
    """Pure scattering conserves radiance under uniform illumination."""
    import drjit as dr
    import mitsuba as mi

    assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    doc, shader = _ketchup()
    shader.setInputValue('specular_ior', 1.)
    shader.setInputValue('specular_roughness', 0.)
    shader.setInputValue('subsurface_radius', 2.)
    shader.setInputValue('subsurface_radius_scale', mx.Color3(1., .875, .75))
    shader.setInputValue('subsurface_color', mx.Color3(1., 1., 1.))
    shader.setInputValue('subsurface_scatter_anisotropy', .3)
    props = _load_sss(doc, 100.)
    assert props['interior']['albedo'] == 1.
    scene = mi.load_dict({
        'type': 'scene', 'integrator': {'type': 'volpath', 'max_depth': 24},
        'sphere': {'type': 'sphere', **props},
        'sky': {'type': 'constant', 'radiance': 1.},
        'view': {'type': 'perspective', 'fov': 10.,
                 'to_world': mi.ScalarTransform4f.translate([0., 0., -3.]),
                 'film': {'type': 'hdrfilm', 'width': 16, 'height': 16}}
    })
    image = np.asarray(mi.render(scene, spp=64, seed=917))
    np.testing.assert_allclose(image[..., :3].mean((0, 1)), 1., atol=.025)


def test_thin_sheet_uses_no_optical_interior():
    doc, shader = _ketchup()
    shader.setInputValue('geometry_thin_walled', True)
    shader.setInputValue('geometry_opacity', .75)
    shader.setInputValue('subsurface_weight', .4)
    shader.setInputValue('subsurface_scatter_anisotropy', -.5)
    shader.setInputValue('emission_luminance', 2.)
    result = load_materialx(doc, luminance_scale=.1)
    assert 'interior' not in result
    assert result['emitter']['twosided'] is True
    bsdf = result['bsdf']
    assert bsdf['geometry_thin_walled'] is True
    assert bsdf['subsurface_weight'] == pytest.approx(.4)
    assert bsdf['subsurface_scatter_anisotropy'] == pytest.approx(-.5)
    assert bsdf['subsurface_color']['value'] == pytest.approx([.164, .006, .002])
    assert 'subsurface_radius_scale' not in bsdf
    assert 'subsurface_radius' not in bsdf
    shader.setInputValue('transmission_weight', .3)
    with pytest.raises(MaterialXError, match='geometry_thin_walled'):
        load_materialx(doc, luminance_scale=.1)


def test_spatial_sheet():
    doc, shader = _ketchup()
    shader.setInputValue('geometry_thin_walled', True)
    shader.removeInput('subsurface_weight')
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    u = doc.addNode('extract', 'U', 'float')
    u.setConnectedNode('in', uv)
    u.setInputValue('index', 0, 'integer')
    shader.setConnectedNode('subsurface_weight', u)
    result = load_materialx(doc)
    assert result['bsdf']['subsurface_weight']['type'] == 'math'
    assert 'interior' not in result
