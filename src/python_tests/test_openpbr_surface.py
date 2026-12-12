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


@pytest.mark.parametrize('kwargs', [
    {},
    {'base_metalness': 1.0, 'specular_color': _color(0.8, 0.55, 1.0)},
    {'transmission_weight': 0.8, 'transmission_color': _color(0.2, 0.5, 1)},
    {'specular_roughness_anisotropy': 0.65, 'base_diffuse_roughness': 0.3},
    {'layer_model': 'cycles', 'coat_weight': 0.3, 'coat_roughness': 0.4},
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
