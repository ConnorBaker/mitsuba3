"""Blender 5.3 rough diffuse, including the full closure's color weight."""

import math

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


@pytest.mark.parametrize('roughness', [0., 5e-6, .4, .95])
@pytest.mark.parametrize('side', [-1., 1.])
def test_colored_rough_diffuse(variant_cuda_ad_rgb, roughness, side):
    albedo = np.array([.2, .5, .85])
    shader = mi.load_dict({
        'type': 'blender_principled', 'spec_ior_level': 0.,
        'base_color': {'type': 'rgb', 'value': albedo.tolist()},
        'diffuse_roughness': roughness, 'two_sided': True,
    })
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0, 0, side)
    ctx = mi.BSDFContext()
    value, pdf = shader.eval_pdf(ctx, si, si.wi, True)

    # At normal incidence G(1)=0 and the azimuth term vanishes.
    # Evaluate the closed form independently of the runtime lobe.
    p = math.pi
    sigma = 0. if roughness < 1e-5 else roughness
    a = 1 / (p + sigma * (p / 2 - 2 / 3))
    e = a * (p + sigma * (2 * p - 5.6) / 3)
    if sigma == 0:
        expected = albedo / p
    else:
        ms = albedo * e / (p * (1 - e) * (1 - albedo * (1 - e)))
        expected = albedo * (a + ms * (1 - a * p) ** 2)
    dr.assert_allclose(value, expected.tolist(), atol=1e-6)
    dr.assert_allclose(pdf, 1 / p, atol=1e-6)
    dr.assert_allclose(shader.eval(ctx, si, -si.wi, True), 0., atol=1e-6)


def _oren_nayar(cos_i, cos_o, tangent_dot, color, sigma):
    """Independent scalar version of Cycles' improved Oren–Nayar intensity."""
    p = math.pi

    def g(c):
        if c < 1e-6:
            return p / 2 - 2 / 3 - c
        s = math.sqrt(1 - c * c)
        return s * (math.acos(c) - 2 / 3 - s * c) + 2 / 3 * s / c * (1 - s**3)

    a = 1 / (p + sigma * (p / 2 - 2 / 3))
    b = sigma * a
    average = a * p + b * (2 * p - 5.6) / 3
    multiple = color * average / (p * (1 - average) * (1 - color * (1 - average)))
    multiple *= (1 - a * p - b * g(cos_i)) * (1 - a * p - b * g(cos_o))
    if tangent_dot > 0:
        tangent_dot /= max(cos_i, cos_o) + np.finfo(np.float32).tiny
    return cos_o * (a + b * tangent_dot + multiple)


@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('tangent', [
    (0., 0., 0.), (0., 0., 1.), (1., 0., 0.), (-.3, .4, .2),
])
def test_rough_diffuse_frame_invariance(variant_cuda_ad_rgb, side, tangent):
    """The azimuth dot product must be finite even with a collapsed UV axis."""
    color = np.array([.2, .5, .85])
    shader = mi.load_dict({'type': 'blender_principled', 'spec_ior_level': 0.,
                           'base_color': {'type': 'rgb', 'value': color.tolist()},
                           'diffuse_roughness': .95, 'two_sided': True})
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(.6, 0., side * .8)
    si.dp_du = mi.Vector3f(*tangent)
    for x in (-.36, .36):
        wo = mi.Vector3f(x, .48, side * .8)
        value, pdf = shader.eval_pdf(mi.BSDFContext(), si, wo, True)
        expected = color * _oren_nayar(.8, .8, .6 * x, color, .95)
        dr.assert_allclose(value, expected.tolist(), atol=1e-6, rtol=1e-5)
        dr.assert_allclose(pdf, .8 / math.pi, atol=1e-6, rtol=1e-5)


def test_rough_diffuse_joint_grazing_limit(variant_cuda_ad_rgb):
    from mitsuba.python.ad.bsdfs.lobes import OrenNayarLobe

    color = np.array([.25, .55, .9])
    c = 1.e-8
    wi = mi.Vector3f(1., 0., c)
    value, pdf = OrenNayarLobe.eval_pdf(wi, wi, mi.Color3f(*color.tolist()), mi.Float(.4))
    expected = _oren_nayar(c, c, 1., color, .4)
    dr.assert_allclose(value, expected.tolist(), atol=1e-6, rtol=1e-5)
    dr.assert_allclose(pdf, c / math.pi, atol=1e-13, rtol=1e-5)


def _sheet(openpbr, base, weight, g, roughness):
    rgb = {'type': 'rgb', 'value': base.tolist()}
    if openpbr:
        return mi.load_dict({
            'type': 'open_pbr_surface', 'geometry_thin_walled': True,
            'specular_weight': 0., 'base_weight': .8, 'base_color': rgb,
            'base_diffuse_roughness': roughness, 'subsurface_weight': weight,
            'subsurface_color': {'type': 'rgb', 'value': [.8, .4, .6]},
            'subsurface_scatter_anisotropy': g,
        })
    return mi.load_dict({
        'type': 'blender_principled', 'cycles_tables': True, 'spec_ior_level': 0.,
        'base_color': rgb, 'diffuse_roughness': roughness,
        'thin_subsurface': weight, 'thin_subsurface_anisotropy': g,
    })


def _sheet_interaction(side):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(.8, 0., .6 * side)
    si.dp_du = mi.Vector3f(1., 0., 0.)
    si.dp_dv = mi.Vector3f(0., 1., 0.)
    return si


@pytest.mark.parametrize('openpbr', [False, True])
@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('g', [-.8, .4])
def test_rough_sheet_azimuth(variant_cuda_ad_rgb, openpbr, side, g):
    base = np.array([.2, .5, .85])
    color = np.array([.8, .4, .6]) if openpbr else base
    shader = _sheet(openpbr, base, .65, g, .6)
    si, ctx = _sheet_interaction(side), mi.BSDFContext()
    for tangent in (-.6, .6):
        def lobe(c):
            return c * _oren_nayar(.6, .8, .8 * tangent, c, .6)
        diffuse = .35 * (.8 if openpbr else 1.) * lobe(base)
        reflected = .65 * .5 * (1. - g) * lobe(color)
        transmitted = .65 * .5 * (1. + g) * lobe(color)
        for sign, expected in [(1., diffuse + reflected), (-1., transmitted)]:
            wo = mi.Vector3f(tangent, 0., .8 * sign * side)
            value = shader.eval(ctx, si, wo)
            dr.assert_allclose(value, expected.tolist(), rtol=1.e-5, atol=1.e-6)


@pytest.mark.parametrize('openpbr', [False, True])
@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('g', [-1., .3, 1.])
def test_sheet_split_and_sampling(variant_cuda_ad_rgb, openpbr, side, g):
    base = np.array([.2, .5, .85])
    color = mi.Color3f(.8, .4, .6) if openpbr else mi.Color3f(*base.tolist())
    shader = _sheet(openpbr, base, 1., g, 0.)
    si, ctx = _sheet_interaction(side), mi.BSDFContext()
    r, t = .5 * (1. - g), .5 * (1. + g)
    for direction, fraction, flag in [
            (side, r, mi.BSDFFlags.DiffuseReflection),
            (-side, t, mi.BSDFFlags.DiffuseTransmission)]:
        wo = mi.Vector3f(0., 0., direction)
        value, pdf = shader.eval_pdf(ctx, si, wo)
        dr.assert_allclose(value, color * (fraction / math.pi), atol=1.e-6)
        dr.assert_allclose(pdf, fraction / math.pi, atol=1.e-6)
        restricted = mi.BSDFContext()
        restricted.type_mask = +flag
        _, conditional = shader.eval_pdf(restricted, si, wo)
        dr.assert_allclose(conditional, 1. / math.pi if fraction else 0., atol=1.e-6)
        dr.assert_allclose(shader.eval(restricted, si, -wo), 0., atol=1.e-6)

    for u in (.05, .95):
        bs, weight = shader.sample(ctx, si, u, [.31, .65])
        positive = u < r
        flag = mi.BSDFFlags.DiffuseReflection if positive else mi.BSDFFlags.DiffuseTransmission
        assert dr.all(bs.sampled_type == +flag)
        assert dr.all((side * bs.wo.z > 0.) == positive)
        dr.assert_allclose(bs.eta, 1.)
        dr.assert_allclose(weight, color, atol=1.e-6)
        value, pdf = shader.eval_pdf(ctx, si, bs.wo)
        dr.assert_allclose(pdf, bs.pdf, atol=1.e-6)
        dr.assert_allclose(value, weight * bs.pdf, atol=1.e-6)


@pytest.mark.parametrize('params,error', [
    ({'type': 'blender_principled', 'thin_subsurface': .6}, 'cycles_tables'),
    ({'type': 'blender_principled', 'thin_subsurface': .6, 'cycles_tables': True,
      'transmission': .2}, 'bulk transmission'),
    ({'type': 'open_pbr_surface', 'geometry_thin_walled': True,
      'transmission_weight': 1.}, 'geometry_thin_walled'),
    ({'type': 'open_pbr_surface', 'geometry_thin_walled': True, 'coat_weight': .5},
     'geometry_thin_walled'),
])
def test_sheet_limits(variant_cuda_ad_rgb, params, error):
    with pytest.raises((RuntimeError, ValueError), match=error):
        mi.load_dict(params)
