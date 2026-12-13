"""Check channel ordering, endpoint slopes and scalar casts of Blender fields."""

import drjit as dr
import mitsuba as mi
import pytest


@pytest.mark.parametrize('extrapolate,expected', [
    (False, [0., .5, 1.]), (True, [-.25, .5, 1.75]),
])
def test_rgb_curve_channelwise_conversion(variant_cuda_ad_rgb, extrapolate, expected):
    # Input channels straddle the domain. The three midpoint entries have
    # different slopes. Reducing the input to luminance first is incorrect.
    field = mi.load_dict({'type': 'rgb_curve', 'table': '0 0 0  .25 .5 .25  1 1 1',
                          'color': {'type': 'srgb', 'color': [-.5, .5, 1.5], 'unbounded': True},
                          'extrapolate': extrapolate})
    si = dr.zeros(mi.SurfaceInteraction3f)
    dr.assert_allclose(field.eval_3(si, True), mi.Color3f(*expected))
    dr.assert_allclose(field.eval_1(si, True), mi.luminance(mi.Color3f(*expected)))


@pytest.mark.parametrize('x,expected', [(-3., -.5), (-1., 0.), (0., .25),
                                        (1., 1.), (2., 1.75)])
def test_float_curve_signed_domain(variant_cuda_ad_rgb, x, expected):
    field = mi.load_dict({'type': 'float_curve', 'value': x, 'factor': .25,
                          'table': '0 .25 1', 'min_x': -1., 'max_x': 1.})
    si = dr.zeros(mi.SurfaceInteraction3f)
    value = .75 * x + .25 * expected
    dr.assert_allclose(field.eval_1(si, True), value)
    dr.assert_allclose(field.eval_3(si, True), mi.Color3f(value))


@pytest.mark.parametrize('props', [
    {'min_x': 1., 'max_x': -1.}, {'min_x': 1.}, {'table': '0 nan 1'},
])
def test_invalid_curve_data(variant_cuda_ad_rgb, props):
    with pytest.raises(RuntimeError, match='finite'):
        mi.load_dict({'type': 'float_curve', 'value': .3, 'table': '0 .25 1', **props})
