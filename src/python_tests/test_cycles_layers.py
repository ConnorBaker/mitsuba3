"""Cycles 5.3.1 Principled surface and emission layer budgets."""

import math

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _interaction(mu):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(math.sqrt(1. - mu**2), 0., mu)
    si.dp_du = mi.Vector3f(1., 0., 0.)
    si.dp_dv = mi.Vector3f(0., 1., 0.)
    return si


def _rgb(values):
    return {'type': 'rgb', 'value': list(values)}


@pytest.mark.parametrize('mu,r,albedo', [
    # Independent trilinear readings from Blender's ggx_gen_schlick_ior_s
    # at (roughness, sqrt(mu), sqrt((1.5-1)/(1.5+1))), F0 = .04.
    (1., 0., .04), (.25, .5, .1482375653), (.05, 0., .75183854),
    (.1, .4, .27722595), (.4, .9, .06050873),
])
def test_coat_coverage(variant_cuda_ad_rgb, mu, r, albedo):
    bsdf = mi.load_dict({
        'type': 'blender_principled', 'cycles_tables': True, 'two_sided': True,
        'spec_ior_level': 0., 'base_color': 1., 'clearcoat': .5,
        'clearcoat_roughness': r, 'clearcoat_ior': 1.5,
        'clearcoat_tint': _rgb((0., .2, 1.)),
    })
    depth = 1.5 / math.sqrt(1.5**2 - 1. + mu**2)
    # The uncovered half stays unchanged even for a black channel, where
    # applying a separate, independent coverage to the tint loses energy.
    expected = .5 + .5 * (1. - albedo) * np.power([0., .2, 1.], depth)
    ctx = mi.BSDFContext()
    ctx.type_mask = +mi.BSDFFlags.DiffuseReflection
    for side in (1., -1.):
        si = _interaction(side * mu)
        wo = mi.Vector3f(0., 0., side)
        value, pdf = bsdf.eval_pdf(ctx, si, wo)
        dr.assert_allclose(value, (expected / math.pi).tolist(), atol=1.e-6)
        dr.assert_allclose(pdf, 1. / math.pi, atol=1.e-6)


@pytest.mark.parametrize('native', [False, True])
def test_layered_emission_sampling(variant_cuda_ad_rgb, native):
    assert mi.variant() == 'cuda_ad_rgb'
    color = np.array([2., 1., .25])
    field = {'type': 'blender_layered_emission', 'radiance': _rgb(color.tolist()),
             'sheen': .8, 'sheen_roughness': .5, 'openpbr_fuzz': native}
    if not native:
        field.update(sheen_tint=_rgb((.2, .1, .05)), clearcoat=.5,
                     clearcoat_roughness=0., clearcoat_ior=1.5,
                     clearcoat_tint=_rgb((0., .2, 1.)))
    scene = mi.load_dict({'type': 'scene', 'panel': {
        'type': 'rectangle', 'emitter': {'type': 'area', 'twosided': not native,
                                        'radiance': field}}})
    light, = scene.emitters()
    for side in (1., -1.):
        # Independent Adobe/Cycles LTC volume fit, roughness .5.
        for mu, albedo in ((1., .018645), (.5, .153873), (.1, .552059)):
            view = mi.Vector3f(math.sqrt(1. - mu**2), 0., side * mu)
            it = dr.zeros(mi.Interaction3f)
            it.p = mi.Point3f(view * 2.)
            si = scene.ray_intersect(mi.Ray3f(it.p, -view))
            assert dr.all(si.is_valid())
            direct = light.eval(si)
            ds, weight = light.sample_direction(it, [.5, .5])
            dr.assert_allclose(light.eval_direction(it, ds), direct, atol=3.e-6)
            dr.assert_allclose(weight * ds.pdf, direct, atol=3.e-6)
            if native:
                expected = color * (1. - .8 * albedo) * (side > 0.)
                dr.assert_allclose(direct, expected.tolist(), atol=3.e-6)
            else:
                # A black coat channel only transmits the uncovered half.
                expected = color[0] * .5 * (1. - .8 * .2 * albedo)
                dr.assert_allclose(direct[0], float(expected), atol=3.e-6)
                if mu == 1.:
                    expected = color * (.5 + .5 * .96 * np.array([0., .2, 1.]))
                    expected *= 1. - .8 * .2 * albedo
                    dr.assert_allclose(direct, expected.tolist(), atol=3.e-6)
    # Reconstruct the opposite ray to check sample_spectrum's view, across
    # both hemispheres and the extra factor of two in two-sided sampling.
    for u in (.13, .25, .56, .79):
        ray, weight = light.sample_ray(0., .5, [.5, .5], [u, .31])
        si = scene.ray_intersect(mi.Ray3f(ray.o + ray.d, -ray.d))
        assert dr.all(si.is_valid())
        dr.assert_allclose(weight, light.eval(si) * (4. * math.pi * (1 if native else 2)),
                           rtol=1.e-5, atol=1.e-5)


@pytest.mark.parametrize('ior,r,mu,ggx,multi', [
    # Direct host evaluation of Cycles 5.3.1 scene/shader.tables with
    # specular tint (1, .2, 0), level .5 and no layers above the dielectric.
    (1.5, .5, .2, .83320594, (.85649605, .85718562, .85735724)),
    (2.4, .8, .1, .78197674, (.81319142, .81638277, .81712891)),
    (3., 1., 1., .74934603, (.89901476, .91626936, .91995729)),
])
@pytest.mark.parametrize('multiscatter', [False, True])
def test_colored_specular_budget(variant_cuda_ad_rgb, ior, r, mu, ggx, multi, multiscatter):
    bsdf = mi.load_dict({
        'type': 'blender_principled', 'cycles_tables': True, 'two_sided': True,
        'spec_ior_level': .5, 'eta': ior, 'roughness': r, 'base_color': 1.,
        'spec_tint': _rgb((1., .2, 0.)), 'multiscatter': multiscatter,
    })
    ctx = mi.BSDFContext()
    ctx.type_mask = +mi.BSDFFlags.DiffuseReflection
    expected = mi.Color3f(*(multi if multiscatter else [ggx] * 3))
    for side in (1., -1.):
        value, pdf = bsdf.eval_pdf(ctx, _interaction(side * mu), mi.Vector3f(0., 0., side))
        dr.assert_allclose(value * math.pi, expected, atol=2.e-6)
        dr.assert_allclose(pdf, 1. / math.pi, atol=1.e-6)


def _regular(values):
    return {'type': 'regular', 'wavelength_min': 400., 'wavelength_max': 700.,
            'values': values}


@pytest.mark.parametrize('profile', ['plain', 'coat_sheen', 'openpbr_fuzz'])
def test_spectral_layered_emission_packets(variant_cuda_ad_spectral, profile):
    from mitsuba.python.ad.bsdfs import microfiber

    radiance = _regular('2.0 1.0 0.25 1.5')
    sheen_tint = _regular('0.2 0.6 0.05 0.45')
    coat_tint = _regular('0.5 0.2 0.8 0.3')
    inputs = {'type': 'blender_layered_emission', 'radiance': radiance}
    if profile == 'coat_sheen':
        inputs.update(sheen=.8, sheen_tint=sheen_tint, clearcoat=.5,
                      clearcoat_ior=1.5, clearcoat_tint=coat_tint)
    elif profile == 'openpbr_fuzz':
        inputs.update(sheen=.8, openpbr_fuzz=True)
    field = mi.load_dict(inputs)
    source = mi.load_dict(radiance)
    sheen_source = mi.load_dict(sheen_tint)
    coat_source = mi.load_dict(coat_tint)
    assert field.out_type() == mi.FieldValueType.Spectrum
    wavelengths = (430., 500., 610., 690.)
    for mu in (1., .25, -.7):
        si = _interaction(mu)
        si.wavelengths = mi.Spectrum(*wavelengths)
        actual = field.eval(si)
        if profile == 'plain':
            dr.assert_allclose(actual, source.eval(si), atol=1e-6)
        if profile == 'coat_sheen' and mu == 1.:
            _, _, albedo = microfiber.lookup(mi.Float(1.), mi.Float(.5))
            expected = source.eval(si) * (1. - .8 * albedo * sheen_source.eval(si))
            expected *= .5 + .5 * .96 * coat_source.eval(si)
            dr.assert_allclose(actual, expected, atol=1e-6, rtol=3e-5)
        if profile == 'openpbr_fuzz':
            _, _, energy = microfiber.lookup(mi.Float(abs(mu)), mi.Float(.5), openpbr=True)
            dr.assert_allclose(actual, source.eval(si) * (1. - .8 * energy), atol=1e-6)
        for lane, wavelength in enumerate(wavelengths):
            si.wavelengths = mi.Spectrum(wavelength)
            dr.assert_allclose(field.eval(si), actual[lane], atol=1e-6, rtol=3e-5)
        si.wavelengths = mi.Spectrum(*reversed(wavelengths))
        dr.assert_allclose(field.eval(si), mi.Spectrum(*reversed(tuple(actual))), atol=1e-6)
        assert dr.all(field.eval(si, False) == 0., axis=None)

        u = mi.Spectrum(.07, .28, .53, .89)
        generated, weighted = field.sample_spectrum(si, u)
        expected_wavelengths, _ = source.sample_spectrum(si, u)
        dr.assert_allclose(generated, expected_wavelengths, atol=1e-5)
        si.wavelengths = generated
        proposal = field.pdf_spectrum(si)
        assert dr.all(proposal > 0., axis=None)
        dr.assert_allclose(proposal, source.pdf_spectrum(si), atol=1e-7)
        dr.assert_allclose(weighted * proposal, field.eval(si), atol=2e-6, rtol=3e-5)


@pytest.mark.parametrize('mapped', [False, True])
def test_spectral_layered_area_proposals(variant_cuda_ad_spectral, mapped):
    radiance = _regular('2.0 1.0 0.25 1.5')
    field = {'type': 'blender_layered_emission', 'radiance': radiance, 'sheen': .8,
             'sheen_tint': _regular('0.9 0.2 0.7 0.3'), 'clearcoat': .7,
             'clearcoat_tint': _regular('0.62 0.21 0.5 0.83')}
    if mapped:
        field['mesh_normal'] = {'type': 'rawconstant',
                                'value': mi.ScalarVector3f(.25, .0, .96)}
    source = mi.load_dict(radiance)
    scene = mi.load_dict({'type': 'scene', 'panel': {
        'type': 'rectangle', 'emitter': {'type': 'area', 'twosided': True,
                                         'radiance': field}}})
    light, = scene.emitters()
    for mu in (.74, -.74):
        view = mi.Vector3f(math.sqrt(1. - mu**2), 0., mu)
        it = dr.zeros(mi.Interaction3f)
        it.p = mi.Point3f(view * 2.)
        it.wavelengths = mi.Spectrum(430., 500., 610., 690.)
        ray = mi.Ray3f(it.p, -view)
        ray.wavelengths = it.wavelengths
        si = scene.ray_intersect(ray)
        direct = light.eval(si)
        ds, weight = light.sample_direction(it, [.5, .5])
        assert ds.pdf[0] > 0.
        dr.assert_allclose(light.eval_direction(it, ds), direct, atol=3e-6)
        dr.assert_allclose(weight * ds.pdf, direct, atol=3e-6)

    for u in (.13, .25, .56, .79):
        ray, weight = light.sample_ray(0., .46, [.5, .5], [u, .31])
        reverse = mi.Ray3f(ray.o + ray.d, -ray.d)
        reverse.wavelengths = ray.wavelengths
        si = scene.ray_intersect(reverse)
        assert dr.all(si.is_valid())
        dr.assert_allclose(weight * source.pdf_spectrum(si),
                           light.eval(si) * (8. * math.pi), rtol=3e-5, atol=1e-5)


def test_spectral_layered_explicit_rgb_radiance(variant_cuda_ad_spectral):
    color = {'type': 'rawconstant', 'value': mi.ScalarVector3f(.8, .3, .2)}
    params = {'type': 'blender_layered_emission', 'radiance': color}
    with pytest.raises((ValueError, RuntimeError), match='explicit RGB radiance'):
        mi.load_dict(params)
    radiance = {'type': 'blender_rgb_radiance', 'color': color}
    layer = mi.load_dict({**params, 'radiance': radiance})
    direct = mi.load_dict(radiance)
    si = _interaction(.75)
    si.wavelengths = mi.Spectrum(430., 500., 610., 690.)
    dr.assert_allclose(layer.eval(si), direct.eval(si), atol=1e-6)


@pytest.mark.parametrize('params,error', [
    ({'openpbr_fuzz': True, 'clearcoat': .5}, 'coat attenuation'),
    ({'clearcoat': .5, 'clearcoat_ior': _regular('1.2 1.4 1.5 1.6')}, 'scalar clearcoat_ior'),
])
def test_spectral_layered_limits(variant_cuda_ad_spectral, params, error):
    with pytest.raises((ValueError, RuntimeError), match=error):
        mi.load_dict({'type': 'blender_layered_emission', 'radiance': 1., **params})


def test_layered_emission_polarization_rejection(variant_cuda_ad_spectral_polarized):
    with pytest.raises((ValueError, RuntimeError), match='unpolarized'):
        mi.load_dict({'type': 'blender_layered_emission', 'radiance': 1.})


@pytest.mark.parametrize('mu', [-.7, -.1, .3, .9])
def test_spectral_facing_coverage(variant_cuda_ad_spectral, mu):
    # Blender Facing at Blend .75 is 1 - |wi.z|^2. The first shader's
    # contribution is the complement. The mask must also apply to sampling.
    profile = {'type': 'irregular', 'wavelengths': '380 490 600 760', 'values': '0.2 0.1 0.5 1'}
    weight = {'type': 'layer_weight', 'weight_type': 'FACING', 'blend': .75}
    glow = mi.load_dict({'type': 'blender_layered_emission',
                         'radiance': profile, 'coverage': {'type': 'math', 'in0': weight,
                                                          'expr': '1 - in[0]'}})
    si = _interaction(mu)
    si.wavelengths = mi.Spectrum(380., 490., 600., 760.)
    dr.assert_allclose(glow.eval(si), mi.Spectrum(.2, .1, .5, 1.) * (mu * mu), atol=1.e-6)
    wavelengths, sample = glow.sample_spectrum(si, mi.Spectrum(.01, .24, .54, .79))
    si.wavelengths = wavelengths
    dr.assert_allclose(sample * glow.pdf_spectrum(si), glow.eval(si), atol=1.e-6)
