"""CUDA transport with separate, spatially varying absorption and scattering."""
import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def grid(values, axis=0, method='trilinear', offset=0.):
    data = np.broadcast_to(np.asarray(values)[:, None, None, :], (4, 4, 4, 3))
    data = np.swapaxes(data, 0, axis).astype('f4').copy()
    return {'type': 'gridvolume', 'grid': mi.VolumeGrid(data), 'filter_type': method,
            'raw': True, 'accel': False,
            'to_world': mi.ScalarTransform4f().translate([-1.+offset, -1., -1.]).scale(2.)}


@pytest.mark.parametrize('method', ['trilinear', 'tricubic'])
def test_separate_filters(variant_cuda_ad_rgb, method):
    a = np.array([1., .25, .5])
    s = np.array([4., 1., .125])
    left = np.array([1., 1., 0., 0.])[:, None]
    scene = {'type': 'heterogeneous', 'sigma_a': grid(left * a, 2, method),
             'sigma_s': grid((1. - left) * s, 2, method), 'majorant_factor': 1.1}
    medium = mi.load_dict(scene)
    x = np.array([-.125, 0., .125])
    p = dr.zeros(mi.MediumInteraction3f, len(x))
    p.p = mi.Point3f(x, 0., 0.)
    r = np.abs(1.5 + 2.*x[:, None] - np.arange(4))
    w = np.maximum(0., 1. - r)
    if method == 'tricubic':
        w = (np.maximum(0., 2. - r)**3 - 4.*w**3) / 6.
    sigma_s, sigma_n, sigma_t = medium.get_scattering_coefficients(p)
    expected = (w @ (1. - left)) * s
    np.testing.assert_allclose(np.asarray(sigma_s).T, expected, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sigma_t).T, expected + (w @ left)*a, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sigma_t + sigma_n), 5.5, atol=1e-5)
    # At x=0, sigma_s must be 2. Interpolating per-voxel albedo yields 1.25.
    assert np.asarray(sigma_s)[0, 1] == pytest.approx(2.)
    params = mi.traverse(medium)
    assert 'sigma_a.data' in params and 'sigma_s.data' in params
    params['sigma_s.data'] = params['sigma_s.data'] * .5
    params.update()
    assert dr.allclose(medium.get_majorant(p), 3.3)
    np.testing.assert_allclose(np.asarray(medium.get_scattering_coefficients(p)[0]).T, .5*expected, atol=1e-5)


def test_invalid_pairs(variant_cuda_ad_rgb):
    field = grid([[.1, .25, .75]])
    base = {'type': 'heterogeneous', 'sigma_a': field, 'sigma_s': grid([[.3, .2, .1]])}
    for attribute in ('sigma_a', 'sigma_s'):
        with pytest.raises(RuntimeError, match='Supply both'):
            mi.load_dict({k: v for k, v in base.items() if k != attribute})
    for extra, reason in (({'albedo': 1.}, 'without sigma_t'),
                          ({'sigma_t': .5}, 'without sigma_t'),
                          ({'sigma_s': grid([[.3, .2, .1]], offset=.5)}, 'same bounding box'),
                          ({'has_spectral_extinction': False}, 'has_spectral_extinction'),
                          ({'scale': -1.}, 'finite and nonnegative')):
        with pytest.raises(RuntimeError, match=reason):
            mi.load_dict({**base, **extra})


def equilibrium(method, medium):
    scene = mi.load_dict({
        'type': 'scene', 'integrator': {'type': method, 'max_depth': 28, 'rr_depth': 32},
        'world': {'type': 'constant', 'radiance': 1.},
        'sensor': {'type': 'orthographic',
                   'to_world': mi.ScalarTransform4f().look_at(
                       origin=[0., 0., 3.], target=[0., 0., 0.], up=[0., 1., 0.]).scale(.25),
                   'film': {'type': 'hdrfilm', 'width': 24, 'height': 24,
                            'pixel_format': 'rgb', 'rfilter': {'type': 'box'}}},
        'box': {'type': 'cube', 'bsdf': {'type': 'null'}, 'interior': medium}})
    image = np.asarray(mi.render(scene, seed=12037, spp=512))
    assert np.isfinite(image).all()
    observed = image.mean((0, 1), dtype=np.float64)
    np.testing.assert_allclose(observed, 1., atol=.012)
    return observed


@pytest.mark.parametrize('method', ['volpath', 'volpathmis'])
def test_thermal_equilibrium(variant_cuda_ad_rgb, method):
    # Under uniform unit illumination the source sigma_a exactly compensates
    # absorption. This holds for constant and spatially varying media.
    a, s = np.array([.1, .25, .45]), np.array([.5, .3, .15])

    def rgb(value):
        return {'type': 'rgb', 'value': value.tolist()}

    uniform = equilibrium(method, {'type': 'homogeneous', 'sigma_t': rgb(a+s),
                                   'albedo': rgb(s/(a+s)), 'emission': rgb(a)})
    constant = equilibrium(method, {'type': 'heterogeneous', 'sigma_a': grid([a]),
                                    'sigma_s': grid([s]), 'emission': grid([a])})
    np.testing.assert_allclose(constant, uniform, atol=.012)
    absorption = np.array([0., .35, .4, 0.])[:, None] * [.7, .2, 1.]
    scattering = np.array([.4, 0., .12, .4])[:, None] * [.4, 1., .6]
    equilibrium(method, {'type': 'heterogeneous', 'sigma_a': grid(absorption),
                         'sigma_s': grid(scattering), 'emission': grid(absorption)})
