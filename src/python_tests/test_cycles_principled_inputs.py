"""Blender 5.3.1 kernel/svm/closure.h input bounds after texture evaluation."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def _hit(u=.25, side=1.):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f(u, .25)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0., 0., side)
    return si


def _shader(**inputs):
    return mi.load_dict({'type': 'blender_principled', 'cycles_tables': True,
                         'roughness': 0., 'multiscatter': False, **inputs})


def _hdr():
    return {'type': 'srgb', 'color': [-.5, .25, 4.], 'unbounded': True}


def test_color_domains(variant_cuda_ad_rgb):
    bsdf = _shader(base_color=_hdr(), spec_tint=_hdr(), clearcoat_tint=_hdr(),
                   sheen_tint=_hdr(), transmission=.5)
    a = bsdf.fetch_attributes(_hit(), True)
    for color in (a.base_color, a.spec_tint, a.clearcoat_tint, a.sheen_tint):
        dr.assert_allclose(color, mi.Color3f(0., .25, 4.))
    for color in (a.metal_color, a.metal_tint):
        dr.assert_allclose(color, mi.Color3f(0., .25, 1.))
    dr.assert_allclose(a.glass_tint, mi.Color3f(0., .5, 1.))


@pytest.mark.parametrize('value', [-1., 2.])
def test_weight_domains(variant_cuda_ad_rgb, value):
    params = {name: {'type': 'uniform', 'value': value} for name in
              ('metallic', 'transmission', 'roughness', 'diffuse_roughness',
               'clearcoat_roughness', 'sheen_roughness', 'anisotropic',
               'spec_ior_level', 'clearcoat', 'sheen', 'clearcoat_ior')}
    a = _shader(**params).fetch_attributes(_hit(), True)
    for name in params:
        if name in ('spec_ior_level', 'clearcoat', 'sheen'):
            ref = max(value, 0.)
        elif name == 'clearcoat_ior':
            ref = max(value, 1.)
        else:
            ref = min(max(value, 0.), 1.)
        dr.assert_allclose(a[name], ref)


def test_mirror_mass(variant_cuda_ad_rgb):
    bsdf = _shader(base_color=_hdr(), metallic={'type': 'uniform', 'value': 2.})
    sample, weight = bsdf.sample(mi.BSDFContext(), _hit(), .25, [.1, .7])
    assert dr.all(sample.is_delta() & (sample.pdf > 0.))
    dr.assert_allclose(weight * sample.pdf, mi.Color3f(0., .25, 1.), atol=2e-6)


@pytest.mark.parametrize('u1', [.01, .5])
def test_glass_mass(variant_cuda_ad_rgb, u1):
    si, ctx = _hit(), mi.BSDFContext()
    overflow = _shader(transmission={'type': 'uniform', 'value': 2.}, base_color=4.)
    reference = _shader(transmission=1., base_color=1.)
    a, w = overflow.sample(ctx, si, u1, [.1, .7])
    b, ref = reference.sample(ctx, si, u1, [.1, .7])
    assert dr.all(a.is_delta() & (a.pdf > 0.))
    for got, want in ((w, ref), (a.wo, b.wo), (a.pdf, b.pdf), (a.eta, b.eta)):
        dr.assert_allclose(got, want, atol=2e-6)


@pytest.mark.parametrize('eta,level', [(4., .5), (4., .8), (.25, .8), (5., 1.25)])
def test_specular_index(variant_cuda_ad_rgb, eta, level):
    bsdf = _shader(eta=eta, spec_ior_level=level)
    f0, index = bsdf._specular_parameters(bsdf.fetch_attributes(_hit(), True))
    ref = 2. * level * ((eta - 1.) / (eta + 1.)) ** 2
    r = math.sqrt(min(.99, ref))
    expected = (1. + r) / (1. - r)
    dr.assert_allclose(f0, ref, atol=1e-6)
    dr.assert_allclose(index, expected if eta >= 1. else 1. / expected, rtol=2e-5)


def test_legacy_profile(variant_cuda_ad_rgb):
    bsdf = _shader(cycles_tables=False, eta=4., metallic=1.5, base_color=_hdr())
    attrs = bsdf.fetch_attributes(_hit(), True)
    dr.assert_allclose(attrs.metallic, 1.5)
    dr.assert_allclose(attrs.metal_color, mi.Color3f(-.5, .25, 4.))
    _, index = bsdf._specular_parameters(attrs)
    dr.assert_allclose(index, (1. + math.sqrt(.3)) / (1. - math.sqrt(.3)))
