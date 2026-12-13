"""CUDA comparisons of native Principled Fields against its scalar model."""

import drjit as dr
import mitsuba as mi
import pytest


def _hit(u, side=1.):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f(u, .25)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = dr.normalize(mi.Vector3f(.2, .1, side))
    return si


def _same(a, b):
    dr.assert_allclose(a, b, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('param,values', [
    ('eta', (1.12, 1.72)), ('specular', (.13, .95)),
    ('eta', (.92, 1.)), ('specular', (0., 1.25)),
])
@pytest.mark.parametrize('transmission,side', [(0., 1.), (.8, 1.), (.8, -1.)])
def test_constant_equivalence(variant_cuda_ad_rgb, param, values, transmission, side):
    ctx = mi.BSDFContext()
    settings = {'type': 'principled', 'spec_trans': transmission,
                'roughness': .38, 'metallic': .13, 'spec_tint': .16,
                'anisotropic': .28, 'clearcoat': .25}
    texture = {'type': 'checkerboard', 'color0': values[0], 'color1': values[1]}
    field = mi.load_dict({**settings, param: texture})
    for u, value in zip((.25, .75), values):
        reference = mi.load_dict({**settings, param: value})
        si = _hit(u, side)
        f, g = field.eval_features(si), reference.eval_features(si)
        for attr in ('diffuse_albedo', 'specular_reflectance',
                     'specular_transmittance', 'roughness', 'wt'):
            _same(getattr(f, attr), getattr(g, attr))
        for sign in [1., -1.]:
            wo = dr.normalize(mi.Vector3f(-.25, .17, sign))
            _same(field.eval(ctx, si, wo), reference.eval(ctx, si, wo))
            _same(field.pdf(ctx, si, wo), reference.pdf(ctx, si, wo))
            for sample in (.02, .48, .99):
                point = mi.Point2f(.38, .21)
                result = field.eval_pdf_sample(ctx, si, wo, sample, point)
                expected = reference.eval_pdf_sample(ctx, si, wo, sample, point)
                for i in (0, 1, 3):
                    _same(result[i], expected[i])
                for key in ('eta', 'pdf', 'wo', 'sampled_type', 'sampled_component'):
                    _same(getattr(result[2], key), getattr(expected[2], key))


def test_field_update_and_ad(variant_cuda_ad_rgb):
    b = mi.load_dict({'type': 'principled',
                      'specular': {'type': 'checkerboard', 'color0': .2, 'color1': .8}})
    p = mi.traverse(b)
    si = _hit(.25)
    si.wi = mi.Vector3f(0., 0., 1.)
    key = 'specular.color0.value'
    p[key] = .45
    p.update()
    dr.enable_grad(p[key])
    p.update()
    f = b.eval_features(si).specular_reflectance
    _same(f, .45 * .08)
    dr.backward(f[0])
    _same(dr.grad(p[key]), .08)
    si.uv = mi.Point2f(.75, .25)
    _same(b.eval_features(si).specular_reflectance, .8 * .08)


def test_exclusive_parameters(variant_cuda_ad_rgb):
    with pytest.raises(RuntimeError, match='either.*eta.*specular'):
        mi.load_dict({'type': 'principled', 'specular': .5, 'eta': {'type': 'checkerboard'}})
