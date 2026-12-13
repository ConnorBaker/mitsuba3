"""Blend BSDF sampling for mixed measures and conditional components."""

import drjit as dr
import mitsuba as mi
import pytest


def _point():
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0., 0., 1.)
    return si


@pytest.mark.parametrize('kind', ['null', 'conductor'])
@pytest.mark.parametrize('index', [0, 1])
def test_discrete_child(variant_cuda_ad_rgb, kind, index):
    si = _point()
    ctx = mi.BSDFContext()
    discrete = {'type': 'null'} if kind == 'null' else {
        'type': 'conductor', 'specular_reflectance': .6,
    }
    # The smooth child has nonzero density at precisely the direction
    # returned by the discrete child, exposing contamination by that PDF.
    smooth = ({'type': 'translucent', 'color': .1} if kind == 'null'
              else {'type': 'diffuse', 'reflectance': .1})
    nested = [mi.load_dict(discrete), mi.load_dict(smooth)]
    point = [.23, .92]
    expected, throughput = nested[0].sample(ctx, si, .3, point)
    assert dr.all(nested[1].pdf(ctx, si, expected.wo) > 0)
    shader = mi.load_dict({
        'type': 'blendbsdf', 'weight': .25,
        'bsdf1': nested[index], 'bsdf2': nested[1 - index],
    })
    bs, weight = shader.sample(ctx, si, .125 if index else .75, point)
    dr.assert_allclose(weight, throughput)
    dr.assert_allclose(bs.pdf, (.25 if index else .75) * expected.pdf)
    dr.assert_allclose(bs.wo, expected.wo)
    assert dr.all(bs.is_delta()) and dr.all(bs.sampled_component == index)
    if kind == 'null':
        dr.assert_allclose(shader.eval_null(si), .25 if index else .75)

    ctx.component = index
    bs, weight = shader.sample(ctx, si, .34, point)
    assert dr.all(bs.sampled_component == index)
    dr.assert_allclose(weight, (.25 if index else .75) * throughput)
    dr.assert_allclose(bs.pdf, expected.pdf)


@pytest.mark.parametrize('weight,xi,index', [
    (0., 0., 0), (1., 0., 1), (.25, .125, 1), (.25, .5, 0),
])
def test_smooth_and_endpoints(variant_cuda_ad_rgb, weight, xi, index):
    shader = mi.load_dict({
        'type': 'blendbsdf', 'weight': weight,
        'bsdf1': {'type': 'diffuse', 'reflectance': .2},
        'bsdf2': {'type': 'diffuse', 'reflectance': .8},
    })
    ctx, si = mi.BSDFContext(), _point()
    bs, throughput = shader.sample(ctx, si, xi, [.26, .15])
    assert dr.all(bs.sampled_component == index)
    dr.assert_allclose(throughput, .2 + weight * .6)
    dr.assert_allclose(bs.pdf, bs.wo.z * dr.inv_pi)
    dr.assert_allclose(throughput * bs.pdf, shader.eval(ctx, si, bs.wo))
