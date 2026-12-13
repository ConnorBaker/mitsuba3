"""Independent checks of glass direction support and energy in both media."""

import drjit as dr
import mitsuba as mi
import pytest


def _hit(side):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0, 0, side)
    si.dp_du = mi.Vector3f(1, 0, 0)
    si.dp_dv = mi.Vector3f(0, 1, 0)
    return si


def _glass(**kw):
    params = {'type': 'blender_principled', 'roughness': 1., 'transmission': 1.,
              'spec_tint': 1., 'eta': 1.45, 'base_color': 1., 'multiscatter': False}
    return mi.load_dict({**params, **kw})


@pytest.mark.parametrize('side', [-1., 1.])
def test_reject_wrong_hemisphere(variant_cuda_ad_rgb, side):
    ctx, bsdf, si = mi.BSDFContext(), _glass(), _hit(side)
    rng = mi.PCG32(size=4096, initstate=mi.UInt64(8))
    u = mi.Point2f(rng.next_float32(), rng.next_float32())
    # White glass assigns positive probability to reflection at every
    # microfacet. Zero selects it even at the minimum reflectance.
    bs, weight = bsdf.sample(ctx, si, mi.Float(0.), u, mi.Bool(True))
    accepted = bs.pdf > 0
    assert dr.all(~accepted | mi.has_flag(bs.sampled_type, mi.BSDFFlags.GlossyReflection))
    assert dr.all(~accepted | (bs.wo.z * side > 0.))
    assert dr.all(accepted | (dr.max(weight) == 0.))
    # The alpha=1 projected visible-normal disk puts half its area above
    # cos(theta_h) = 1/sqrt(2). Both acceptance and rejection must occur.
    assert 1750 < int(dr.count(accepted)[0]) < 2350


@pytest.mark.parametrize('side', [-1., 1.])
def test_reject_invisible_transmission_half_vector(variant_cuda_ad_rgb, side):
    ctx, bsdf, si = mi.BSDFContext(), _glass(), _hit(side)
    # For either incident medium the reconstructed half-vector of this
    # refracted direction has a positive dot product with *both* rays.
    invalid = mi.Vector3f(.8, 0., -.6 * side)
    value, pdf = bsdf.eval_pdf(ctx, si, invalid)
    dr.assert_allclose(value, 0.)
    dr.assert_allclose(pdf, 0.)
    value, pdf = bsdf.eval_pdf(ctx, si, -si.wi)
    assert dr.all((dr.min(value) > 0.) & (pdf > 0.))


@pytest.mark.parametrize('side,energy', [(1., .9015014), (-1., .4425910)])
def test_current_energy_scale(variant_cuda_ad_rgb, side, energy):
    ctx, si = mi.BSDFContext(), _hit(side)
    plain = _glass(cycles_tables=True)
    multi = _glass(cycles_tables=True, multiscatter=True)
    for wo in (si.wi, -si.wi):
        dr.assert_allclose(multi.eval(ctx, si, wo) * energy,
                           plain.eval(ctx, si, wo), rtol=5e-6)


@pytest.mark.parametrize('side', [-1., 1.])
def test_clear_rough_glass_furnace(variant_cuda_ad_rgb, side):
    # Sample the actual closure, including its interleaved lobe choices and
    # rejected samples. The tables were computed by independent Cycles code.
    ctx, si = mi.BSDFContext(), _hit(side)
    multi = _glass(cycles_tables=True, multiscatter=True)
    rng = mi.PCG32(size=131072, initstate=mi.UInt64(172))
    u = mi.Point2f(rng.next_float32(), rng.next_float32())
    bs, weight = multi.sample(ctx, si, rng.next_float32(), u, mi.Bool(True))
    assert dr.all(dr.isfinite(weight), axis=None)
    assert dr.all((bs.pdf == 0.) | ((bs.wo.z * side > 0.)
                  == mi.has_flag(bs.sampled_type, mi.BSDFFlags.GlossyReflection)))
    dr.assert_allclose(dr.mean(weight[0]), 1., atol=.015)


def test_colored_glass_does_not_steer_diffuse(variant_cuda_ad_rgb):
    # The probability of first picking diffuse is independent of the sampled
    # glass half-vector, even for a saturated tint and inside incidence.
    ctx, si = mi.BSDFContext(), _hit(-1.)
    bsdf = _glass(cycles_tables=True, transmission=.5,
                  base_color={'type': 'rgb', 'value': [.04, .25, .81]})
    rng = mi.PCG32(size=512, initstate=mi.UInt64(473))
    u = mi.Point2f(rng.next_float32(), rng.next_float32())
    for i in range(1, 16):
        bs, _ = bsdf.sample(ctx, si, mi.Float(i / 16.), u, mi.Bool(True))
        diffuse = mi.has_flag(bs.sampled_type, mi.BSDFFlags.DiffuseReflection)
        assert dr.all(diffuse) or not dr.any(diffuse)


def test_white_metal_at_normal_incidence(variant_cuda_ad_rgb):
    bsdf = mi.load_dict({'type': 'blender_principled', 'roughness': 1.,
                        'metallic': 1., 'base_color': 1., 'cycles_tables': True})
    ctx, si = mi.BSDFContext(), _hit(1.)
    # D=1/pi, G=F=1, and 1 - log(2) directional reflectance at alpha=1.
    dr.assert_allclose(bsdf.eval(ctx, si, si.wi), 1. / (4. * dr.pi * .306853), rtol=5e-6)
