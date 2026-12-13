"""CUDA dielectric film, compared with independent Cycles 5.3.1 RGB anchors."""

import math

import drjit as dr
import mitsuba as mi
import pytest


def _interaction(mu, side=1., u=.25):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f(u, .25)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(math.sqrt(1. - mu * mu), 0., side * mu)
    return si


def _shader(**args):
    assert mi.variant() == 'cuda_ad_rgb'
    return mi.load_dict({'type': 'blender_principled', 'cycles_tables': True,
                         'two_sided': True, 'multiscatter': False, 'base_color': 0.,
                         'eta': 1.5, 'roughness': 0., 'spec_ior_level': .5,
                         'thin_film_thickness': 400., 'thin_film_ior': 1.33, **args})


def _mass(bsdf, si):
    ctx = mi.BSDFContext()
    ctx.type_mask = +mi.BSDFFlags.DeltaReflection
    sample, weight = bsdf.sample(ctx, si, .23, [.41, .75])
    assert dr.all(sample.is_delta() & (sample.pdf > 0.))
    return weight * sample.pdf


@pytest.mark.parametrize('film,depth,ior,mu,reference', [
    # Direct three-order complex Airy sums from scene/shader.tables and
    # ShaderManager::compute_thin_film_table, XYZ D65 -> linear Rec.709.
    (1.33, 400., 1.5, 1., (.017798984, .040089080, .012923862)),
    (1.33, 400., 1.5, .3, (.195462359, .142487189, .149011587)),
    (1.75, 247., 1.22, .5, (.125980550, .228119012, .199218544)),
    (1.33, 400., 1., .7, (.108152467, .081220989, 0.)),
    (1.33, 1800., 1.5, .1, (.538544863, .539783069, .542865034)),
    (1.33, .7, 1.5, .4, (.132472997, .132456306, .132423263)),
    (.8, 311., 1.5, .3, (1., 1., 1.)),
    (1.33, 89., .75, .4, (1., 1., 1.)),
])
def test_film_angular_mass(variant_cuda_ad_rgb, film, depth, ior, mu, reference):
    bsdf = _shader(eta=ior, thin_film_thickness=depth, thin_film_ior=film)
    for side in (1., -1.):
        dr.assert_allclose(_mass(bsdf, _interaction(mu, side)), mi.Color3f(*reference),
                           atol=2.e-6)


def test_tint_and_scene_gamut(variant_cuda_ad_rgb):
    args = dict(eta=1.22, thin_film_thickness=247., thin_film_ior=1.75,
                spec_tint={'type': 'rgb', 'value': [.2, .5, .9]})
    value = _mass(_shader(**args), _interaction(.5))
    dr.assert_allclose(value, mi.Color3f(.037019334, .139205461, .183107270), atol=2.e-6)
    # Swap R and B in the working-space transform. Tint acts after the
    # conversion, so use white for this independent color-space check.
    swapped = _shader(thin_film_xyz_to_rgb=(
        '.0556301,-.2039770,1.0569715,-.9692436,1.8759675,.0415551,'
        '3.2409699,-1.5373832,-.4986108'))
    dr.assert_allclose(_mass(swapped, _interaction(1.)),
                       mi.Color3f(.012923862, .040089080, .017798984), atol=2.e-6)


def test_film_glossy_and_diffuse_budget(variant_cuda_ad_rgb):
    bsdf = _shader(base_color=1., roughness=.5)
    si, ctx = _interaction(1.), mi.BSDFContext()
    ctx.type_mask = +mi.BSDFFlags.GlossyReflection
    glossy, pdf = bsdf.eval_pdf(ctx, si, si.wi)
    normal_d_over_four = 1. / (4. * math.pi * .5**4)
    dr.assert_allclose(pdf, normal_d_over_four, atol=2.e-6)
    dr.assert_allclose(glossy / normal_d_over_four,
                       mi.Color3f(.017798984, .040089080, .012923862), atol=2.e-6)
    ctx.type_mask = +mi.BSDFFlags.DiffuseReflection
    diffuse, _ = bsdf.eval_pdf(ctx, si, si.wi)
    dr.assert_allclose(math.pi * diffuse, 1. - .040089080, atol=2.e-6)


def test_varying_thickness_and_ior(variant_cuda_ad_rgb):
    bsdf = _shader(thin_film_thickness={'type': 'checkerboard', 'color0': .1, 'color1': 400.},
                   thin_film_ior={'type': 'checkerboard', 'color0': 1.75, 'color1': 1.33})
    # At the cutoff Cycles uses the ordinary opaque dielectric.
    dr.assert_allclose(_mass(bsdf, _interaction(1., u=.25)), .04, atol=2.e-6)
    dr.assert_allclose(_mass(bsdf, _interaction(1., u=.75)),
                       mi.Color3f(.017798984, .040089080, .012923862), atol=2.e-6)


@pytest.mark.parametrize('args', [
    {'transmission': .5}, {'metallic': .1}, {'thin_subsurface': .2}, {'cycles_tables': False},
])
def test_film_profiles(variant_cuda_ad_rgb, args):
    with pytest.raises((ValueError, RuntimeError), match='opaque dielectric'):
        _shader(**args)
