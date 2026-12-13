"""OpenPBR 1.1 controls and the shared Blender scattering implementation."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def _interaction():
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = dr.normalize(mi.Vector3f(0.3, 0.2, 0.93))
    si.dp_du = mi.Vector3f(1, 0, 0)
    si.dp_dv = mi.Vector3f(0, 1, 0)
    return si


def _color(*v):
    return {'type': 'rgb', 'value': list(v)}


def test_input_transforms(variant_cuda_ad_rgb):
    from mitsuba.python.ad.bsdfs.openpbr import modulated_ior, anisotropic_parameters
    from mitsuba.python.ad.bsdfs.lobes import microfacet_compute_alphas, fresnel_f82_tint

    for eta in (0.8, 1.4, 1.5):
        for weight in (0, 0.4, 1, 1.25):
            effective = modulated_ior(mi.Float(eta), mi.Float(weight))[0]
            assert ((effective - 1) / (effective + 1)) ** 2 == pytest.approx(
                weight * ((eta - 1) / (eta + 1)) ** 2, abs=1e-6)
    for a in (0, 0.2, 0.85):
        r, a_blender = anisotropic_parameters(mi.Float(0.43), mi.Float(a))
        ax, ay = microfacet_compute_alphas(r, a_blender)
        assert (ay / ax)[0] == pytest.approx(1 - a, abs=1e-6)
        assert ax[0]**2 + ay[0]**2 == pytest.approx(2 * 0.43**4)
    base = mi.Color3f(0.2, 0.3, 0.4)
    tint = mi.Color3f(0.9, 0.45, 0.7)
    f82 = fresnel_f82_tint(mi.Float(1 / 7), base, tint)
    assert dr.allclose(f82, tint * (base + (1 - base) * (6 / 7)**5))
    assert dr.allclose(fresnel_f82_tint(mi.Float(1), base, tint), base)
    assert dr.allclose(fresnel_f82_tint(mi.Float(0), base, tint), 1)


def test_diffuse_limit_and_alpha_zero(variant_cuda_ad_rgb):
    base = (0.2, 0.5, 0.7)
    props = {'type': 'open_pbr_surface', 'base_color': _color(*base),
             'base_weight': 0.4, 'specular_weight': 0.0}
    b = mi.load_dict(props)
    ctx = mi.BSDFContext()
    wo = mi.Vector3f(0, 0, 1)
    value, pdf = b.eval_pdf(ctx, _interaction(), wo)
    assert dr.allclose(value, mi.Color3f(*base) * (0.4 / math.pi), atol=1e-5)
    assert dr.allclose(pdf, 1 / math.pi, atol=1e-5)
    for kind, name in [('blender_principled', 'alpha'),
                       ('open_pbr_surface', 'geometry_opacity')]:
        null = mi.load_dict({'type': kind, name: 0.0})
        assert dr.allclose(null.eval_null(_interaction()), 1)
        sample, weight = null.sample(ctx, _interaction(), 0.3, [0.1, 0.7], True)
        assert dr.all(mi.has_flag(sample.sampled_type, mi.BSDFFlags.Null))
        assert dr.allclose(weight, 1)


@pytest.mark.parametrize('side', [1., -1.])
@pytest.mark.parametrize('transmission_color', [.0, .8])
def test_initial_glass_reflection_tint(variant_cuda_ad_rgb, side, transmission_color):
    # OpenPBR 1.1, Dielectric base. The specular tint affects the initial
    # reflection only, including for colored glass and total absorption.
    params = {'type': 'open_pbr_surface', 'transmission_weight': 1.,
              'transmission_color': transmission_color, 'specular_roughness': .5}
    tint = (.15, .4, .65)
    tinted = mi.load_dict({**params, 'specular_color': _color(*tint)})
    white = mi.load_dict(params)
    ctx, si = mi.BSDFContext(), _interaction()
    si.wi = mi.Vector3f(0., 0., side)
    for reflection in (True, False):
        wo = si.wi if reflection else -si.wi
        ref = white.eval(ctx, si, wo)
        if reflection or transmission_color:
            assert dr.all(dr.min(ref) > 0)
        scale = mi.Color3f(*tint) if reflection and side > 0 else 1.
        dr.assert_allclose(tinted.eval(ctx, si, wo), ref * scale, rtol=2e-6, atol=1e-7)
        if side < 0.:
            dr.assert_allclose(tinted.pdf(ctx, si, wo), white.pdf(ctx, si, wo),
                               rtol=2e-6, atol=1e-7)


def test_tint_preserves_diffuse_energy(variant_cuda_ad_rgb):
    ctx, si, wo = mi.BSDFContext(), _interaction(), mi.Vector3f(0, 0, 1)

    def substrate(tint):
        params = {'type': 'open_pbr_surface', 'specular_color': tint,
                  'specular_roughness': .6}
        both = mi.load_dict({**params, 'base_color': _color(.2, .5, .8)})
        highlight = mi.load_dict({**params, 'base_color': 0.})
        return both.eval(ctx, si, wo) - highlight.eval(ctx, si, wo)

    expected = substrate(1.)
    assert dr.all(dr.min(expected) > 0)
    dr.assert_allclose(substrate(.0), expected, rtol=2e-6, atol=1e-7)
    dr.assert_allclose(substrate(_color(.1, .2, .3)), expected, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize('kwargs', [
    {},
    {'base_metalness': 1.0, 'specular_color': _color(0.8, 0.55, 1.0)},
    {'transmission_weight': 0.8, 'transmission_color': _color(0.2, 0.5, 1)},
    {'specular_roughness_anisotropy': 0.65, 'base_diffuse_roughness': 0.3},
    {'layer_model': 'cycles', 'coat_weight': 0.3, 'coat_roughness': 0.4},
    {'layer_model': 'cycles', 'fuzz_weight': 0.8, 'fuzz_roughness': 0.7},
])
def test_sample_eval_pdf_agree(variant_cuda_ad_rgb, kwargs):
    b = mi.load_dict({'type': 'open_pbr_surface', **kwargs})
    rng = mi.PCG32(size=512)
    ctx = mi.BSDFContext()
    sample, weight = b.sample(ctx, _interaction(), rng.next_float32(),
                              mi.Point2f(rng.next_float32(), rng.next_float32()), True)
    assert dr.all(dr.isfinite(weight), axis=None)
    valid = sample.pdf > 0
    assert dr.count(valid)[0] > 100
    value, pdf = b.eval_pdf(ctx, _interaction(), sample.wo)
    assert dr.allclose(dr.select(valid, pdf, 0), sample.pdf, atol=1e-5)
    assert dr.allclose(weight * sample.pdf, dr.select(valid, value, 0), atol=1e-5)


@pytest.mark.parametrize('key', [
    'transmission_depth', 'transmission_dispersion_scale', 'subsurface_weight',
    'thin_film_weight', 'coat_weight', 'fuzz_weight', 'geometry_thin_walled',
])
def test_unsupported_lobe_is_named(variant_cuda_ad_rgb, key):
    with pytest.raises((RuntimeError, ValueError), match=key):
        mi.load_dict({'type': 'open_pbr_surface', key: 1.0})


@pytest.mark.parametrize('r,a', [(.4, .65), (1., .8), (.91, .99), (1., 1.)])
def test_base_anisotropic_axes(variant_cuda_ad_rgb, r, a):
    b = mi.load_dict({'type': 'open_pbr_surface', 'base_color': 1.,
                      'base_metalness': 1., 'specular_roughness': r,
                      'specular_roughness_anisotropy': a})
    si, ctx = _interaction(), mi.BSDFContext()
    si.wi = mi.Vector3f(0., 0., 1.)
    ax = r**2 * math.sqrt(2. / (1. + (1. - a)**2))
    ay = max((1. - a) * ax, 1e-4)
    # Specular reflection, normal incidence, unit Fresnel. Compensation
    # changes the value but not the sampling density of the visible GGX.
    _, pdf = b.eval_pdf(ctx, si, si.wi)
    dr.assert_allclose(pdf, 1. / (4. * math.pi * ax * ay), rtol=2e-5)
    rng = mi.PCG32(size=128)
    sample, _ = b.sample(ctx, si, rng.next_float32(),
                         mi.Point2f(rng.next_float32(), rng.next_float32()), True)
    valid = sample.pdf > 0.
    assert dr.any(valid)
    assert not dr.any(valid & sample.is_delta())
    dr.assert_allclose(dr.select(valid, sample.sampled_roughness_squared, ax * ay),
                       ax * ay, rtol=2e-5)


def _view(mu, phi):
    s = math.sqrt(1. - mu**2)
    return mi.Vector3f(s * math.cos(phi), s * math.sin(phi), mu)


def test_anisotropic_ggx_albedo(variant_cuda_ad_rgb):
    from mitsuba.python.ad.bsdfs import openpbr_ggx
    from mitsuba.python.ad.bsdfs.openpbr import anisotropic_axes

    # Reference values use a 640 x 640 integration of G2/G1 after
    # reflecting in the unstretched world frame. The first point is
    # also analytic for alpha_t = alpha_b = 1.
    for r, a, mu, phi, expected in [
        (1., 0., 1., 0., 1. - math.log(2.)),
        (1., .8, 1., 0., .36592493),
        (1., .8, .35, 0., .59970240),
        (.9, .95, .6, math.pi / 2., .46832941),
        (.91, .99, .6, .7, .53030695),
        (.6, .4, .85, .5, .80976182),
        (.9, .6, .1, 1.4, .69053503),
    ]:
        axes = anisotropic_axes(mi.Float(r), mi.Float(a))
        scale, e = openpbr_ggx.reflection(axes, _view(mu, phi), 1.)
        dr.assert_allclose(e, expected, atol=.001)
        dr.assert_allclose(e * scale, 1., atol=1e-6)


@pytest.mark.parametrize('r,a,mu,phi', [
    (1., .8, 1., 0.), (1., .8, .35, 0.), (.9, .95, .6, math.pi / 2.),
])
def test_anisotropic_white_metal(variant_cuda_ad_rgb, r, a, mu, phi):
    b = mi.load_dict({'type': 'open_pbr_surface', 'base_color': 1.,
                      'base_metalness': 1., 'specular_roughness': r,
                      'specular_roughness_anisotropy': a})
    si = _interaction()
    si.wi = _view(mu, phi)
    n = 128
    i = dr.arange(mi.UInt32, n * n)
    u = mi.Point2f(mi.Float(i % n) + .5, mi.Float(i // n) + .5) / n
    sample, weight = b.sample(mi.BSDFContext(), si, .5, u, True)
    assert dr.all(dr.isfinite(weight), axis=None)
    # Count rejected reflections as zero. Normalizing by accepted rays
    # alone hides a large fraction of the loss in a very rough conductor.
    energy = dr.mean(dr.select(sample.pdf > 0., weight, 0.), axis=1)
    dr.assert_allclose(energy, 1., atol=.012)


def test_no_implicit_spectral_profile(variant_cuda_ad_spectral):
    with pytest.raises((ValueError, RuntimeError), match='RGB'):
        mi.load_dict({'type': 'open_pbr_surface'})


def test_no_implicit_polarized_profile(variant_cuda_ad_spectral_polarized):
    with pytest.raises((ValueError, RuntimeError), match='RGB'):
        mi.load_dict({'type': 'open_pbr_surface'})


def _checkers(lo, hi):
    return {'type': 'checkerboard', 'color0': lo, 'color1': hi}


@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('case', ['opaque', 'glass', 'coated'])
def test_spatial_ior_and_weight(variant_cuda_ad_rgb, side, case):
    indices, weights = (.85, 1.6), (.4, 1.2)
    params = {'type': 'open_pbr_surface', 'base_color': .7,
              'specular_roughness': .38, 'specular_color': _color(.9, .5, .7)}
    if case == 'glass':
        params.update(transmission_weight=.8, transmission_color=.6)
    if case == 'coated':
        params.update(layer_model='openpbr_coat', coat_weight=.7, coat_ior=1.4)
    field = mi.load_dict({**params, 'specular_ior': _checkers(*indices),
                          'specular_weight': _checkers(*weights)})
    si, ctx = _interaction(), mi.BSDFContext()
    si.wi.z *= side
    for u, eta, weight in zip((.25, .75), indices, weights):
        si.uv = mi.Point2f(u, .25)
        ref = mi.load_dict({**params, 'specular_ior': eta, 'specular_weight': weight})
        expected = eta
        if case == 'coated':
            expected = .3 * eta + .7 * max(eta / 1.4, 1.4 / eta)
        amp = math.sqrt(weight) * (expected - 1.) / (expected + 1.)
        dr.assert_allclose(field.fetch_attributes(si, True).eta, (1. + amp) / (1. - amp))
        for wo in (si.wi, -si.wi):
            for a, b in zip(field.eval_pdf(ctx, si, wo), ref.eval_pdf(ctx, si, wo)):
                dr.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
        for u1 in (.15, .8):
            a, w = field.sample(ctx, si, u1, [.2, .6])
            b, v = ref.sample(ctx, si, u1, [.2, .6])
            for x, y in ((a.pdf, b.pdf), (a.wo, b.wo), (a.eta, b.eta), (w, v)):
                dr.assert_allclose(x, y, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('eta,weight', [(1., .7), (1.6, 0.)])
def test_no_index_contrast(variant_cuda_ad_rgb, eta, weight):
    si = _interaction()
    bsdf = mi.load_dict({'type': 'open_pbr_surface', 'transmission_weight': 1.,
                         'specular_ior': eta, 'specular_weight': weight,
                         'specular_roughness': .25, 'transmission_color': .8})
    b, w = bsdf.sample(mi.BSDFContext(), si, .15, [.2, .6])
    assert dr.all(mi.has_flag(b.sampled_type, mi.BSDFFlags.DeltaTransmission))
    dr.assert_allclose(b.wo, -si.wi)
    dr.assert_allclose(b.eta, 1.)
    dr.assert_allclose(b.pdf, 1.)
    assert dr.all(dr.isfinite(w) & (w > 0.), axis=None)


def test_openpbr_ior_traversal(variant_cuda_ad_rgb):
    bsdf = mi.load_dict({'type': 'open_pbr_surface',
                         'specular_ior': _checkers(1.3, 1.7),
                         'specular_weight': _checkers(.4, 1.2)})
    p = mi.traverse(bsdf)
    p['specular_ior.color0.value'] = 1.4
    p['specular_weight.color0.value'] = 1.
    p.update()
    si = _interaction()
    si.uv = mi.Point2f(.25, .25)
    dr.assert_allclose(bsdf.fetch_attributes(si, True).eta, 1.4)
    with pytest.raises((ValueError, RuntimeError), match='specular_ior'):
        mi.load_dict({'type': 'open_pbr_surface', 'cycles_tables': False,
                      'specular_ior': _checkers(1.3, 1.7)})
    with pytest.raises((ValueError, RuntimeError), match='specular_weight'):
        mi.load_dict({'type': 'open_pbr_surface', 'cycles_tables': False,
                      'transmission_weight': 1., 'specular_weight': _checkers(.5, 1.)})


def test_sheen_table_endpoints_and_bilinear(variant_cuda_ad_rgb):
    from mitsuba.python.ad.bsdfs import microfiber
    # Three consecutive 32x32 tables in Blender 5.3.1's shader.tables.
    a, b, r = microfiber.lookup(mi.Float(16 / 31), mi.Float(16 / 31))
    assert dr.allclose(a, 0.49060, atol=2e-6)
    assert dr.allclose(b, -0.05014, atol=2e-6)
    assert dr.allclose(r, 0.15718, atol=2e-6)
    a, b, r = microfiber.lookup(mi.Float(30 / 31), mi.Float(1))
    assert dr.allclose(a, 0.87952, atol=2e-6)
    assert dr.allclose(b, 0.00009, atol=2e-6)
    assert dr.allclose(r, 0.34897, atol=2e-6)
    # A directional albedo of zero disables the entire lobe.
    assert dr.allclose(microfiber.lookup(mi.Float(1), mi.Float(0))[2], 0)


def test_roughness_changes_sheen(variant_cuda_ad_rgb):
    from mitsuba.python.ad.bsdfs import microfiber
    wi = dr.normalize(mi.Vector3f(0.8, 0.1, 0.5))
    rng = mi.PCG32(size=2048)
    sample2 = mi.Point2f(rng.next_float32(), rng.next_float32())
    albedos = []
    for roughness in (0.4, 0.85):
        rough = mi.Float(roughness)
        wo = microfiber.sample(wi, rough, sample2)
        value, pdf = microfiber.eval_pdf(wi, wo, rough)
        assert dr.all(pdf > 0)
        assert dr.all(wo.z >= 0)
        assert dr.allclose(dr.norm(wo), 1)
        actual = dr.mean(value / pdf)
        assert dr.allclose(actual, microfiber.lookup(wi.z, rough)[2])
        albedos.append(actual[0])
    assert abs(albedos[0] - albedos[1]) > 0.01
