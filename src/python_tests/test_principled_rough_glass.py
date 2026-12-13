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
