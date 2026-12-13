"""Opaque OpenPBR coating with the published albedo-scaling approximation."""

import math

import drjit as dr
import numpy as np
import pytest

import mitsuba as mi


def _interaction(mu=1.):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(math.sqrt(1. - mu * mu), 0., mu)
    si.dp_du = mi.Vector3f(1, 0, 0)
    si.dp_dv = mi.Vector3f(0, 1, 0)
    return si


def _opaque(**inputs):
    prop = {'type': 'open_pbr_surface', 'layer_model': 'openpbr_coat',
            'coat_weight': 1., 'coat_ior': 1.5, 'coat_roughness': 0.,
            'specular_weight': 0.}
    return mi.load_dict({**prop, **inputs})


def _color(*channels):
    return {'type': 'rgb', 'value': list(channels)}


def _fresnel(mu, eta):
    ct = np.sqrt(1. - (1. - mu * mu) / eta**2)
    rs = (mu - eta * ct) / (mu + eta * ct)
    rp = (eta * mu - ct) / (eta * mu + ct)
    return .5 * (rs**2 + rp**2)


@pytest.mark.parametrize('coverage', [.4, 1.])
@pytest.mark.parametrize('darkening', [0., .5, 1.])
def test_coated_lambertian(variant_cuda_ad_rgb, coverage, darkening):
    # OpenPBR 1.1, Coat, Darkening. At normal incidence and zero coat
    # roughness the direct reflection is discrete and the base is diffuse.
    color = (.25, .5, 1.)
    bsdf = _opaque(base_color=_color(*color), coat_weight=coverage,
                   coat_darkening=darkening)
    si, ctx = _interaction(), mi.BSDFContext()
    value, _ = bsdf.eval_pdf(ctx, si, si.wi)
    f0 = .04
    # Integrate the ideal dielectric albedo to check the shared fit.
    x, w = np.polynomial.legendre.leggauss(64)
    mu = .5 * (x + 1.)
    f = np.dot(w, mu * _fresnel(mu, 1.5))
    k = 1. - (1. - f) / 1.5**2
    delta = (1. - k) / (1. - k * np.array(color))
    scale = 1. + coverage * darkening * (delta - 1.)
    expected = np.array(color) * (1. - coverage * f0) * scale / math.pi
    dr.assert_allclose(value, expected.tolist(), rtol=2e-5, atol=2e-6)
    ctx.type_mask = +mi.BSDFFlags.DeltaReflection
    bs, weight = bsdf.sample(ctx, si, .5, [.4, .7], True)
    assert dr.all(bs.is_delta())
    dr.assert_allclose(bs.pdf, 1.)
    dr.assert_allclose(weight, f0 * coverage, atol=2e-6)


@pytest.mark.parametrize('mu_i,mu_o', [(1., 1.), (.8, .45), (.45, .8)])
def test_two_way_absorption(variant_cuda_ad_rgb, mu_i, mu_o):
    color = (.2, .45, .9)
    si, ctx = _interaction(mu_i), mi.BSDFContext()
    wo = mi.Vector3f(0., math.sqrt(1. - mu_o**2), mu_o)
    clear = _opaque().eval(ctx, si, wo)
    tint = _opaque(coat_color=_color(*color)).eval(ctx, si, wo)
    optical_depth = sum(.5 / math.sqrt(1. - (1. - mu**2) / 1.5**2)
                        for mu in (mu_i, mu_o))
    dr.assert_allclose(tint / clear, [v**optical_depth for v in color], atol=2e-6)


@pytest.mark.parametrize('ior,coat_ior', [(1.3, 1.7), (1.7, 1.3)])
def test_coat_ior_and_roughening(variant_cuda_ad_rgb, ior, coat_ior):
    from mitsuba.python.ad.bsdfs.openpbr import coated_base_parameters
    coverage, r, rc = .6, .2, .35
    eta, rough = coated_base_parameters(
        mi.Float(ior), mi.Float(r), mi.Float(coat_ior), mi.Float(rc), coverage)
    ratio = max(ior, coat_ior) / min(ior, coat_ior)
    dr.assert_allclose(eta, .4 * ior + coverage * ratio)
    dr.assert_allclose(rough, .4 * r + coverage * (r**4 + 2 * rc**4)**.25)


@pytest.mark.parametrize('r,a', [(.4, .65), (1., .8), (.91, .99)])
def test_coat_anisotropic_axes(variant_cuda_ad_rgb, r, a):
    bsdf = _opaque(base_color=0., coat_roughness=r, coat_roughness_anisotropy=a)
    si, ctx = _interaction(), mi.BSDFContext()
    assert mi.has_flag(bsdf.flags(), mi.BSDFFlags.Anisotropic)
    # At normal incidence the visible-normal density simplifies to D/4.
    ax = r**2 * math.sqrt(2. / (1. + (1. - a)**2))
    ay = (1. - a) * ax
    theta = .45
    for axis, alpha in [(0, ax), (1, ay)]:
        wo = mi.Vector3f(0., 0., math.cos(theta))
        wo[axis] = math.sin(theta)
        value, pdf = bsdf.eval_pdf(ctx, si, wo)
        c, s = math.cos(theta / 2.), math.sin(theta / 2.)
        d = 1. / (math.pi * ax * ay * ((s / alpha)**2 + c**2)**2)
        g = 2. / (1. + math.sqrt(1. + (alpha * math.tan(theta))**2))
        dr.assert_allclose(pdf, d / 4., rtol=1e-5)
        dr.assert_allclose(value, float(d * _fresnel(c, 1.5) * g / 4.), rtol=2e-5)


def test_mixed_coat_sampling(variant_cuda_ad_rgb):
    bsdf = _opaque(specular_weight=.8, coat_weight=.7, coat_roughness=.35,
                   coat_roughness_anisotropy=.65, coat_color=_color(.2, .4, .9))
    si, ctx = _interaction(.7), mi.BSDFContext()
    for u in (.01, .3, .8, .999):
        bs, weight = bsdf.sample(ctx, si, u, [.05, .8], True)
        assert dr.all((bs.pdf > 0.) & ~bs.is_delta())
        value, pdf = bsdf.eval_pdf(ctx, si, bs.wo)
        dr.assert_allclose(value, weight * bs.pdf, rtol=2e-5)
        dr.assert_allclose(pdf, bs.pdf, rtol=2e-5)


@pytest.mark.parametrize('options,error', [
    ({'transmission_weight': .4}, 'opaque'),
    ({'coat_weight': 0., 'fuzz_weight': .1, 'transmission_weight': .2}, 'opaque'),
    ({'fuzz_weight': .1, 'geometry_coat_normalmap': .5}, 'separate shading normals'),
    ({'coat_ior': .9}, 'coat_ior'),
    ({'cycles_tables': False}, 'GGX tables'),
    ({'layer_model': 'cycles', 'coat_darkening': .1}, 'coat_darkening'),
    ({'layer_model': 'cycles', 'coat_roughness_anisotropy': .5}, 'anisotropy'),
])
def test_coat_limits(variant_cuda_ad_rgb, options, error):
    with pytest.raises((RuntimeError, ValueError), match=error):
        _opaque(**options)


# Independent bilinear samples of the volume fit in openpbr_ltc_data.h
# (Adobe openpbr-bsdf c91aad1d). μ is the cosine toward the camera.
@pytest.mark.parametrize('mu,roughness,a,b,energy', [
    (1., .5, .567760, .000085, .018645),
    (.5, .5, .472705, -.048285, .1538725),
    (.1, .5, .3229585, -.150540, .552059),
    (.1, .8, .6195586, -.1051678, .6421526),
])
def test_fuzz_over_diffuse(variant_cuda_ad_rgb, mu, roughness, a, b, energy):
    si, ctx = _interaction(mu), mi.BSDFContext()
    coverage, tint = .7, (0., .2, .7)
    wo = mi.Vector3f(.48, .64, .6)
    length2 = (.48 * a + .6 * b)**2 + (.64 * a)**2 + .6**2
    ltc = .6 / math.pi * (a / length2)**2
    for model in ('openpbr_coat', 'cycles'):
        bsdf = _opaque(layer_model=model, coat_weight=0., base_color=1.,
                       fuzz_weight=coverage, fuzz_color=_color(*tint),
                       fuzz_roughness=roughness)
        # In the ASWF model, color scales the reflected lobe only. Cycles
        # uses the maximum reflected color channel for its layering budget.
        scale = max(tint) if model == 'cycles' else 1.
        substrate = .6 / math.pi * (1. - scale * coverage * energy)
        target = [substrate + coverage * t * energy * ltc for t in tint]
        dr.assert_allclose(bsdf.eval(ctx, si, wo), target, rtol=2.e-5, atol=1.e-6)


def test_black_fuzz_over_coat(variant_cuda_ad_rgb):
    si, ctx = _interaction(.1), mi.BSDFContext()
    wo = mi.Vector3f(0., 0., 1.)
    for model, attenuation in [('openpbr_coat', 1. - .552059), ('cycles', 1.)]:
        clear = _opaque(layer_model=model)
        black = _opaque(layer_model=model, fuzz_weight=1., fuzz_color=0.)
        base = clear.eval(ctx, si, wo)
        assert dr.all(dr.min(base) > 0.)
        dr.assert_allclose(black.eval(ctx, si, wo), attenuation * base, rtol=2.e-5)
        # The same attenuation applies to the coat's discrete reflection.
        delta = mi.BSDFContext()
        delta.type_mask = +mi.BSDFFlags.DeltaReflection
        _, plain = clear.sample(delta, si, .5, [.4, .7], True)
        bs, weight = black.sample(delta, si, .5, [.4, .7], True)
        assert dr.all(bs.is_delta() & (bs.pdf == 1.))
        dr.assert_allclose(weight, attenuation * plain, rtol=2.e-5)


@pytest.mark.parametrize('mu,roughness,energy', [(.1, .5, .552059), (1./62., 0., .000005)])
def test_isolated_fuzz_sampling(variant_cuda_ad_rgb, mu, roughness, energy):
    # At zero roughness the tabulated fit still reflects at grazing.
    si, ctx = _interaction(mu), mi.BSDFContext()
    bsdf = _opaque(coat_weight=0., base_color=0., fuzz_weight=1.,
                   fuzz_color=_color(.35, .65, .95), fuzz_roughness=roughness)
    rng = mi.PCG32(size=128)
    bs, weight = bsdf.sample(ctx, si, rng.next_float32(),
                             mi.Point2f(rng.next_float32(), rng.next_float32()), True)
    assert dr.all((bs.pdf > 0.) & ~bs.is_delta())
    value, pdf = bsdf.eval_pdf(ctx, si, bs.wo)
    dr.assert_allclose(weight, energy * mi.Color3f(.35, .65, .95), rtol=2.e-5, atol=1.e-10)
    dr.assert_allclose(value, weight * bs.pdf, rtol=2.e-5, atol=1.e-10)
    dr.assert_allclose(pdf, bs.pdf, rtol=2.e-5)
