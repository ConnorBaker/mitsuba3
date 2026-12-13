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


def test_no_implicit_spectral_profile(variant_cuda_ad_spectral):
    with pytest.raises((ValueError, RuntimeError), match='RGB'):
        mi.load_dict({'type': 'open_pbr_surface'})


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
