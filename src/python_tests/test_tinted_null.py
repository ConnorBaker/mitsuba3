"""An index-matched dielectric is a colored, non-refracting interface."""

import drjit as dr
import mitsuba as mi
import pytest


@pytest.mark.parametrize('side', [-1., 1.])
def test_matched_interface(variant_cuda_ad_rgb, side):
    color = [.2, .5, .8]
    shader = mi.load_dict({
        'type': 'thindielectric', 'int_ior': 1., 'ext_ior': 1.,
        'specular_reflectance': 0.,
        'specular_transmittance': {'type': 'rgb', 'value': color},
    })
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wi = mi.Vector3f(.6, 0, .8 * side)
    dr.assert_allclose(shader.eval_null(si), color)
    sample, weight = shader.sample(mi.BSDFContext(), si, mi.Float([0., .25, .999]), [.4, .5])
    assert dr.all(sample.is_null())
    dr.assert_allclose(sample.pdf, 1.)
    dr.assert_allclose(sample.wo, -si.wi)
    dr.assert_allclose(weight, color)
