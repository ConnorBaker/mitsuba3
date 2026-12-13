"""Exact Blender 5.3.1 table points and independent VNDF integrals."""

import drjit as dr
import mitsuba as mi
import pytest


def test_grid_indices(variant_cuda_ad_rgb):
    from mitsuba.python.ad.bsdfs import cycles_ggx as ggx

    ggx.prepare(glass=True, schlick=True)
    # All three axes hit entry 10 of 32 in the source data.
    r = mi.Float(10. / 31.)
    mu = dr.square(r)
    eta = (1. + mu) / (1. - mu)
    f = mi.Spectrum(.25, .5, .75)

    def scale(e, avg):
        return 1. + (1. / e - 1.) * f * avg / (1. - f * (1. - avg))

    factor, energy = ggx.reflection(r, mu, f)
    dr.assert_allclose(energy, .882750, atol=2e-6)
    dr.assert_allclose(factor, scale(.882750, .970160), atol=2e-6)
    dr.assert_allclose(ggx.transmission(r, mu, eta, f), scale(.925700, .991878), atol=2e-6)
    dr.assert_allclose(ggx.transmission(r, mu, 1 / eta, f), scale(.839093, .963150), atol=2e-6)
    dr.assert_allclose(ggx.schlick(r, mu, eta, f), f + (1. - f) * .272059, atol=2e-6)


@pytest.mark.parametrize('roughness,cosine,reflection,front,back', [
    (1., 1., .3068528, .90165, .44148),
    (.9, 1., .41997, .93095, .55051),
    (1., .2, .64165, .70128, .48573),
])
def test_independent_ggx_integrals(variant_cuda_ad_rgb, roughness, cosine,
                                   reflection, front, back):
    from mitsuba.python.ad.bsdfs import cycles_ggx as ggx

    ggx.prepare(glass=True)
    r, mu, eta, f = mi.Float(roughness), mi.Float(cosine), mi.Float(1.45), mi.Spectrum(1.)
    # Quadrature over a 384 x 384 projected visible-normal disk, including
    # rejection at the geometric horizon. The tolerance covers interpolation
    # between the finite set of table indices and quadrature error.
    factor, energy = ggx.reflection(r, mu, f)
    dr.assert_allclose(energy, reflection, atol=.002)
    dr.assert_allclose(factor * energy, 1., atol=1e-6)
    dr.assert_allclose(1 / ggx.transmission(r, mu, eta, f), front, atol=.002)
    dr.assert_allclose(1 / ggx.transmission(r, mu, 1 / eta, f), back, atol=.002)
