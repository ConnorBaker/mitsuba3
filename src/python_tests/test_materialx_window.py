"""The smooth OpenPBR window limit and its exact Mitsuba counterpart."""

import math

import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx


def _window():
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Window', 'surfaceshader')
    doc.addMaterialNode('Pane', shader)
    shader.setInputValue('geometry_thin_walled', True)
    shader.setInputValue('transmission_weight', 1.)
    shader.setInputValue('specular_roughness', 0.)
    shader.setInputValue('specular_color', mx.Color3(.7, .2, 1.))
    shader.setInputValue('transmission_color', mx.Color3(.1, .8, .5))
    return doc, shader


@pytest.mark.parametrize('ior,scale,expected', [
    (1.5, 1., 1.5), (1.5, .25, 11. / 9.), (.8, .25, 17. / 19.), (1.7, 0., 1.),
])
def test_smooth_window(ior, scale, expected):
    doc, shader = _window()
    shader.setInputValue('specular_ior', ior)
    shader.setInputValue('specular_weight', scale)
    # Finite optical depth cannot create an interior in the thin-wall limit.
    shader.setInputValue('transmission_depth', 3.)
    shader.setInputValue('transmission_scatter', mx.Color3(.3, .1, 0.))
    shape = load_materialx(doc)
    assert set(shape) == {'bsdf'}
    bsdf = shape['bsdf']
    assert bsdf['type'] == 'thindielectric'
    assert bsdf['ext_ior'] == 1.
    assert bsdf['int_ior'] == pytest.approx(expected)
    r = bsdf['specular_reflectance']
    t = bsdf['specular_transmittance']
    assert r['specular_color']['value'] == pytest.approx([.7, .2, 1.])
    assert t['normal_transmittance']['value'] == pytest.approx([.1, .8, .5])
    assert r['normal_transmittance'] == t['normal_transmittance']
    assert r['ior'] == t['ior'] == bsdf['int_ior']
    shader.setInputValue('transmission_color', mx.Color3(1., 1., 1.))
    plain = load_materialx(doc)['bsdf']
    assert plain['specular_transmittance'] == {'type': 'rgb', 'value': [1., 1., 1.]}
    assert plain['specular_reflectance']['value'] == pytest.approx([.7, .2, 1.])


@pytest.mark.parametrize('key,value', [
    ('transmission_weight', .8), ('base_metalness', .1), ('subsurface_weight', .1),
    ('geometry_opacity', .8), ('specular_roughness', .2), ('coat_weight', .2),
    ('fuzz_weight', .3), ('thin_film_weight', .6), ('transmission_dispersion_scale', 1.),
])
def test_window_limits(key, value):
    doc, shader = _window()
    shader.setInputValue(key, value)
    with pytest.raises(MaterialXError, match='geometry_thin_walled|' + key):
        load_materialx(doc)


def test_cuda_window_polarization_guard(variant_cuda_ad_spectral_polarized):
    doc, _ = _window()
    with pytest.raises(MaterialXError, match='unpolarized'):
        load_materialx(doc)


def test_cuda_window_tint_field(variant_cuda_ad_rgb):
    import drjit as dr
    import mitsuba as mi

    doc, shader = _window()
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    u = doc.addNode('extract', 'U', 'float')
    u.setConnectedNode('in', uv)
    u.setInputValue('index', 0, 'integer')
    mix = doc.addNode('mix', 'Gradient', 'color3')
    mix.setInputValue('bg', mx.Color3(0., .5, 1.))
    mix.setInputValue('fg', mx.Color3(1., .5, 0.))
    mix.setConnectedNode('mix', u)
    shader.setConnectedNode('transmission_color', mix)
    shader.setInputValue('specular_ior', 1.5)
    bsdf = mi.load_dict(load_materialx(doc)['bsdf'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wi = mi.Vector3f(0., 0., 1.)
    for pos in (.15, .5, .9):
        si.uv = mi.Point2f(pos, .5)
        color = mi.Color3f(pos, .5, 1. - pos)
        expected = color * (.96**2) / (1. - dr.square(.04 * color))
        dr.assert_allclose(bsdf.eval_null(si), expected, atol=1.e-6)


@pytest.mark.parametrize('mu', [1., .6, .1])
@pytest.mark.parametrize('variant', ['variant_cuda_ad_rgb', 'variant_cuda_ad_spectral'])
def test_cuda_window_flux(request, variant, mu):
    request.getfixturevalue(variant)
    import drjit as dr
    import mitsuba as mi

    doc, shader = _window()
    shader.setInputValue('specular_ior', 1.5)
    bsdf = mi.load_dict(load_materialx(doc)['bsdf'])
    ct = math.sqrt(1. - (1. - mu**2) / 1.5**2)
    rs = (mu - 1.5 * ct) / (mu + 1.5 * ct)
    rp = (1.5 * mu - ct) / (1.5 * mu + ct)
    f = .5 * (rs**2 + rp**2)
    # Sum the actual slab series instead of using the closed form.
    reflected, transmitted = [], []
    si = dr.zeros(mi.SurfaceInteraction3f)
    if mi.is_spectral:
        si.wavelengths = mi.Spectrum(415., 483., 537., 669.)

    def channels(rgb):
        if not mi.is_spectral:
            return rgb
        field = mi.load_dict({'type': 'srgb', 'color': mi.ScalarColor3f(*rgb)})
        return [component[0] for component in field.eval(si)]

    for tint, color in zip(channels((.7, .2, 1.)), channels((.1, .8, .5))):
        a = color**(1. / ct)
        r = f + sum((1. - f)**2 * f**(2*i+1) * a**(2*i+2) for i in range(256))
        t = sum((1. - f)**2 * f**(2*i) * a**(2*i+1) for i in range(256))
        assert r + t < 1.
        reflected.append(r * tint)
        transmitted.append(t)
    reflected, transmitted = mi.Spectrum(*reflected), mi.Spectrum(*transmitted)
    for side in (-1., 1.):
        si.n = mi.Normal3f(0., 0., 1.)
        si.sh_frame = mi.Frame3f(si.n)
        si.wi = mi.Vector3f(math.sqrt(1. - mu**2), 0., mu * side)
        dr.assert_allclose(bsdf.eval_null(si), transmitted, atol=1.e-6)
        for u, expected, kind in ((0., reflected, mi.BSDFFlags.DeltaReflection),
                                   (.999, transmitted, mi.BSDFFlags.Null)):
            sample, weight = bsdf.sample(mi.BSDFContext(), si, u, [.5, .5])
            assert dr.all(sample.sampled_type == +kind)
            dr.assert_allclose(weight * sample.pdf, expected, atol=1.e-6)


@pytest.mark.parametrize('ior,mu', [(1., .5), (.7, .2)])
def test_cuda_matched_and_total_reflection(variant_cuda_ad_rgb, ior, mu):
    import drjit as dr
    import mitsuba as mi

    doc, shader = _window()
    shader.setInputValue('specular_ior', ior)
    bsdf = mi.load_dict(load_materialx(doc)['bsdf'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wi = mi.Vector3f(math.sqrt(1. - mu**2), 0., mu)
    sample, weight = bsdf.sample(mi.BSDFContext(), si, .5, [.2, .8])
    if ior == 1.:
        expected = dr.square(mi.Color3f(.1, .8, .5))
        dr.assert_allclose(bsdf.eval_null(si), expected, atol=1.e-6)
    else:
        expected = mi.Color3f(.7, .2, 1.)
        dr.assert_allclose(bsdf.eval_null(si), 0.)
    dr.assert_allclose(weight * sample.pdf, expected, atol=1.e-6)


@pytest.mark.parametrize('ior,weight', [(1., 1.), (1.7, 0.)])
def test_cuda_grazing_matched_tint(variant_cuda_ad_rgb, ior, weight):
    import drjit as dr
    import mitsuba as mi

    doc, shader = _window()
    shader.setInputValue('specular_ior', ior)
    shader.setInputValue('specular_weight', weight)
    shader.setInputValue('transmission_color', mx.Color3(1., .5, 0.))
    bsdf = mi.load_dict(load_materialx(doc)['bsdf'])
    for mu in (-.125, 1.e-5, -1.e-5, 0.):
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.wi = mi.Vector3f(math.sqrt(1. - mu**2), 0., mu)
        # The unabsorbed channel survives all path lengths, including
        # the grazing limit. An index-matched pane has no reflected mass.
        expected = mi.Color3f(1., .5**(1. / abs(mu)) if mu else 0., 0.)
        dr.assert_allclose(bsdf.eval_null(si), expected, atol=1.e-6)
        bs, value = bsdf.sample(mi.BSDFContext(), si, 0., [.2, .8])
        assert dr.all(bs.is_null() & (bs.pdf == 1.))
        dr.assert_allclose(value, expected, atol=1.e-6)
