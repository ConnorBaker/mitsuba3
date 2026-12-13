"""Discrete and continuous measures for paired Principled microfacets."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def _hit(side=1.):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0., 0., side)
    si.dp_du = mi.Vector3f(1., 0., 0.)
    si.dp_dv = mi.Vector3f(0., 1., 0.)
    return si


def _principled(**kwargs):
    params = {'type': 'blender_principled', 'eta': 1.5, 'base_color': 1.,
              'roughness': 0., 'cycles_tables': True, 'multiscatter': False}
    return mi.load_dict({**params, **kwargs})


@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('alpha', [1., .5])
@pytest.mark.parametrize('multiscatter', [True, False])
def test_pure_glass(variant_cuda_ad_rgb, side, alpha, multiscatter):
    ctx, si = mi.BSDFContext(), _hit(side)
    bsdf = _principled(transmission=1., alpha=alpha, multiscatter=multiscatter)
    for u, reflection, pdf in [(.01, True, .04), (.3, False, .96)]:
        bs, weight = bsdf.sample(ctx, si, u, [.6, .3], True)
        assert dr.all(bs.is_delta() & ~bs.is_null())
        dr.assert_allclose(bs.wo, si.wi if reflection else -si.wi)
        dr.assert_allclose(bs.pdf, alpha * pdf, rtol=2e-6)
        dr.assert_allclose(bs.eta, 1. if reflection else 1.5**side)
        dr.assert_allclose(bs.sampled_roughness_squared, 0.)
        dr.assert_allclose(weight, 1., atol=2e-6)
        value, continuous_pdf = bsdf.eval_pdf(ctx, si, bs.wo)
        dr.assert_allclose(value, 0.)
        dr.assert_allclose(continuous_pdf, 0.)
    if alpha < 1.:
        bs, weight = bsdf.sample(ctx, si, .8, [.6, .3], True)
        assert dr.all(bs.is_null())
        dr.assert_allclose(bs.pdf, 1. - alpha)
        dr.assert_allclose(weight, 1.)


@pytest.mark.parametrize('metallic', [0., .75])
def test_coincident_metal_and_glass(variant_cuda_ad_rgb, metallic):
    ctx, si = mi.BSDFContext(), _hit()
    bsdf = _principled(transmission=1., metallic=metallic, base_color=.25)
    reflection = metallic * .25 + (1 - metallic) * .04
    transmission = (1 - metallic) * .96 * .5
    pdf = 0.
    for u, mass in [(0., reflection), (.999, transmission)]:
        bs, weight = bsdf.sample(ctx, si, u, [.1, .5], True)
        assert dr.all(bs.is_delta())
        dr.assert_allclose(weight * bs.pdf, mass, rtol=2e-6)
        pdf += bs.pdf[0]
    assert pdf == pytest.approx(1., abs=2e-6)


@pytest.mark.parametrize('side', [-1., 1.])
def test_context_masks_and_oblique_refraction(variant_cuda_ad_rgb, side):
    ctx, si = mi.BSDFContext(), _hit(side)
    si.wi = mi.Vector3f(.3, .4, side * math.sqrt(.75))
    bsdf = _principled(transmission=1.)
    ctx.type_mask = +mi.BSDFFlags.DeltaTransmission
    bs, weight = bsdf.sample(ctx, si, .01, [.9, .7], True)
    f, cos_t, _, inv_eta = mi.fresnel(mi.Float(math.sqrt(.75)), 1.5**side)
    dr.assert_allclose(bs.wo, mi.Vector3f(-.3 * inv_eta, -.4 * inv_eta, side * cos_t))
    dr.assert_allclose(bs.pdf, 1.)
    dr.assert_allclose(weight, 1. - f)
    ctx.type_mask = +mi.BSDFFlags.GlossyTransmission
    bs, weight = bsdf.sample(ctx, si, .01, [.9, .7], True)
    dr.assert_allclose(bs.pdf, 0.)
    dr.assert_allclose(weight, 0.)


def test_internal_total_reflection(variant_cuda_ad_rgb):
    ctx, si = mi.BSDFContext(), _hit(-1.)
    si.wi = mi.Vector3f(.8, 0., -.6)
    bs, weight = _principled(transmission=1.).sample(ctx, si, .9, [.2, .7], True)
    assert dr.all(mi.has_flag(bs.sampled_type, mi.BSDFFlags.DeltaReflection))
    dr.assert_allclose(bs.wo, mi.Vector3f(-.8, 0., -.6))
    dr.assert_allclose(bs.pdf, 1.)
    dr.assert_allclose(weight, 1.)


def test_sharp_highlight_with_diffuse_substrate(variant_cuda_ad_rgb):
    ctx, si, bsdf = mi.BSDFContext(), _hit(), _principled(base_color=.5)
    # The smooth density remains the diffuse density, even at the mirror.
    bs, weight = bsdf.sample(ctx, si, .999, [.6, .7], True)
    assert dr.all(bs.is_delta())
    dr.assert_allclose(weight * bs.pdf, .04, rtol=2e-6)
    continuous, pdf = bsdf.eval_pdf(ctx, si, bs.wo)
    dr.assert_allclose(continuous, .96 * .5 / math.pi, atol=2e-6)
    dr.assert_allclose(pdf, (1. - bs.pdf) / math.pi, atol=2e-6)
    ctx.type_mask = +mi.BSDFFlags.DiffuseReflection
    diffuse, pdf = bsdf.eval_pdf(ctx, si, bs.wo)
    dr.assert_allclose(diffuse, continuous)
    dr.assert_allclose(pdf, 1. / math.pi, atol=2e-6)


def test_component_and_null_conditioning(variant_cuda_ad_rgb):
    ctx, si = mi.BSDFContext(), _hit()
    bsdf = _principled(transmission=1., alpha=.3, metallic=.5, base_color=.25)
    # Component 0 diffuse, 1 glass, 2 metallic / dielectric, 3 opacity.
    for i, flags, mass in [
        (1, mi.BSDFFlags.DeltaReflection, .3 * .5 * .04),
        (1, mi.BSDFFlags.DeltaTransmission, .3 * .5 * .96 * .5),
        (2, mi.BSDFFlags.DeltaReflection, .3 * .5 * .25),
        (3, mi.BSDFFlags.Null, .7),
    ]:
        ctx.component, ctx.type_mask = i, +flags
        bs, weight = bsdf.sample(ctx, si, .99, [.4, .8], True)
        assert dr.all(mi.has_flag(bs.sampled_type, flags) & (bs.sampled_component == i))
        dr.assert_allclose(bs.pdf, 1., atol=1e-6)
        dr.assert_allclose(weight, mass, atol=1e-6)


def test_coincident_sharp_clearcoat(variant_cuda_ad_rgb):
    ctx, si = mi.BSDFContext(), _hit()
    bsdf = _principled(metallic=1., clearcoat=1., clearcoat_ior=1.5, clearcoat_roughness=0.)
    for u in (.001, .99):
        bs, weight = bsdf.sample(ctx, si, u, [.6, .7], True)
        assert dr.all(bs.is_delta())
        dr.assert_allclose(bs.pdf, 1.)
        dr.assert_allclose(weight, 1., atol=2e-6)


@pytest.mark.parametrize('roughness,floor,sharp', [
    (.0037, 0., True), (.0038, 0., False), (0., .12, False),
])
def test_physical_width_and_glossy_filter(variant_cuda_ad_rgb, roughness, floor, sharp):
    # Cycles classifies the product of the two filtered alphas at 2e-10.
    ctx, si = mi.BSDFContext(), _hit()
    si.min_alpha = mi.Float(floor)
    bsdf = _principled(roughness=roughness, transmission=1.)
    bs, weight = bsdf.sample(ctx, si, .5, [.1, .2], True)
    assert dr.all((bs.pdf > 0.) & (bs.is_delta() == sharp))
    assert dr.all(dr.isfinite(weight), axis=None)
    dr.assert_allclose(bs.sampled_roughness_squared, max(roughness**2, floor)**2,
                       atol=1e-14, rtol=2e-6)
    if not sharp:
        value, pdf = bsdf.eval_pdf(ctx, si, bs.wo)
        dr.assert_allclose(pdf, bs.pdf, rtol=3e-5)
        dr.assert_allclose(value, weight * bs.pdf, rtol=3e-5)


def test_generic_profile_keeps_continuous_measure(variant_cuda_ad_rgb):
    bsdf = _principled(cycles_tables=False, transmission=1.)
    assert not mi.has_flag(bsdf.flags(), mi.BSDFFlags.DeltaReflection)
