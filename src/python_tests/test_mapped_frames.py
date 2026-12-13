"""Mapped shading frames with degenerate tangents or UVs."""

import drjit as dr
import mitsuba as mi
import pytest


@pytest.mark.parametrize('normal,derivative', [
    ((0., 0., 1.), (0., 0., 0.)),
    ((0., 0., 0.), (1., 0., 0.)),
    ((1., 0., 0.), (1., 0., 0.)),
])
def test_degenerate_tangent_basis(variant_cuda_ad_rgb, normal, derivative):
    from mitsuba.python.ad.bsdfs.common import tangent_frame
    frame = tangent_frame(mi.Vector3f(normal), mi.Vector3f(derivative))
    for axis in (frame.n, frame.s, frame.t):
        dr.assert_allclose(dr.norm(axis), 1.)
    dr.assert_allclose(dr.cross(frame.s, frame.t), frame.n)


def test_missing_derivatives_keep_bsdf_finite(variant_cuda_ad_rgb):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0, 0, 1)
    bsdf = mi.load_dict({'type': 'blender_principled', 'cycles_tables': True,
                        'base_color': .5, 'roughness': .4})
    bs, value = bsdf.sample(mi.BSDFContext(), si, mi.Float(.3), mi.Point2f(.2, .5), mi.Bool(True))
    assert dr.all((bs.pdf > 0.) & (dr.min(value) > 0.))
    assert dr.all(dr.isfinite(bs.wo), axis=None)
