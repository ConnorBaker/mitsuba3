"""Closed-form or quadrature checks with no environment or surface lights."""

import math

import mitsuba as mi
import numpy as np
import pytest


INTEGRATORS = ('volpath', 'volpathmis')


def _scene(integrator, medium, **extra):
    return {
        'type': 'scene',
        'integrator': {'type': integrator, 'rr_depth': 32, 'max_depth': 8, **extra},
        'sensor': {
            'type': 'orthographic',
            'to_world': mi.ScalarTransform4f().look_at(
                origin=[0, 0, 3], target=[0, 0, 0], up=[0, 1, 0]).scale(.25),
            'film': {'type': 'hdrfilm', 'width': 24, 'height': 24,
                     'pixel_format': 'rgba', 'rfilter': {'type': 'box'}}},
        'box': {'type': 'cube', 'bsdf': {'type': 'null'}, 'interior': medium},
    }


def _render(scene, spp=4):
    image = np.asarray(mi.render(mi.load_dict(scene), seed=671, spp=spp))
    assert image.shape == (24, 24, 4) and np.isfinite(image).all()
    return image


def _length(sigma, distance=2.):
    return -math.expm1(-sigma * distance) / sigma if sigma else distance


@pytest.mark.parametrize('integrator', INTEGRATORS)
@pytest.mark.parametrize('sigma', [0., 1e-7, 0.27, 12.])
def test_emitting_slab(variants_all_rgb, integrator, sigma):
    # One analytic estimate for the entire unscattered ray. Changing
    # extinction must not multiply the source coefficient by sigma_a.
    scene = _scene(integrator, {'type': 'homogeneous', 'sigma_t': sigma,
                                'albedo': 0., 'emission': .4, 'emission_scale': 3.})
    image = _render(scene)
    np.testing.assert_allclose(image[..., :3], 1.2 * _length(sigma), rtol=2e-4)
    assert np.all(image[..., 3] == 1.)
    scene['integrator']['hide_emitters'] = True
    assert np.all(_render(scene)[..., :3] == 0.)


@pytest.mark.parametrize('integrator', INTEGRATORS)
def test_unattenuated_channel_and_occluder(variants_all_rgb, integrator):
    # Both intervals end at the first opaque face (z=0.25).
    scene = _scene(integrator, {
        'type': 'homogeneous', 'albedo': 0.,
        'sigma_t': {'type': 'rgb', 'value': [0., .25, .75]},
        'emission': {'type': 'rgb', 'value': [.8, .5, .25]},
    })
    scene['stop'] = {'type': 'rectangle',
                     'to_world': mi.ScalarTransform4f().translate([0, 0, .25]),
                     'bsdf': {'type': 'diffuse', 'reflectance': 0.}}
    expected = np.array([.8 * .75, .5 * _length(.25, .75), .25 * _length(.75, .75)])
    image = _render(scene, 32)
    np.testing.assert_allclose(image[..., :3], np.broadcast_to(expected, image[..., :3].shape),
                               atol=1.5e-4, rtol=2e-4)


def test_emission_and_transparent_film(variants_all_rgb):
    scene = _scene('volpath', {'type': 'homogeneous', 'sigma_t': 0.,
                                'albedo': 0., 'emission': 0.5}, film_transparent=True)
    image = _render(scene)
    assert np.all(image[..., 3] == 0.)
    np.testing.assert_allclose(image[..., :3], 1., atol=2e-4)


def _grid(z):
    shape = (len(z), 4, 4, 1)
    grid = np.broadcast_to(np.array(z, np.float32)[:, None, None, None], shape).copy()
    return {'type': 'gridvolume', 'grid': mi.VolumeGrid(grid), 'filter_type': 'trilinear',
            'wrap_mode': 'clamp', 'accel': False,
            'to_world': mi.ScalarTransform4f().translate([-1, -1, -1]).scale(2.)}


@pytest.mark.parametrize('integrator', INTEGRATORS)
@pytest.mark.parametrize('spectral, factor', [(True, 1.), (True, 4.), (False, 3.)])
def test_tracking_source(variants_all_rgb, integrator, spectral, factor):
    # This emissive grid varies along the ray. Use a separate quadrature
    # reference, including the clamp to first and last voxel centers.
    density, values = .65, [.03, .2, .4, .83]
    scene = _scene(integrator, {
        'type': 'heterogeneous', 'sigma_t': _grid([density] * 4),
        'albedo': 0., 'emission': _grid(values), 'majorant_factor': factor,
        'has_spectral_extinction': spectral,
    })
    t = (np.arange(65536) + .5) * (2. / 65536)
    source = np.interp(1. - .5 * t, [.125, .375, .625, .875], values)
    expected = 2. * np.mean(source * np.exp(-density * t))
    image = _render(scene, 512)
    np.testing.assert_allclose(image[..., :3].mean((0, 1)), expected, atol=.007)


@pytest.mark.parametrize('integrator', INTEGRATORS)
def test_optically_clear_grid(variants_all_rgb, integrator):
    medium = {'type': 'heterogeneous', 'sigma_t': _grid([0.] * 4),
              'albedo': 0., 'emission': _grid([.25] * 4)}
    with pytest.raises(RuntimeError, match='emission_sampling_rate'):
        mi.load_dict(medium)
    medium['emission_sampling_rate'] = 2.
    scene = _scene(integrator, medium)
    np.testing.assert_allclose(_render(scene, 256)[..., :3].mean(), .5, atol=.005)


@pytest.mark.parametrize('integrator', INTEGRATORS)
def test_emission_survives_secondary_segment(variants_all_rgb, integrator):
    # The near diffuse surface sees a unit-radiance unbounded medium:
    # a homogeneous isotropic source in absorbing air. The camera sees
    # the same medium up to the surface and a Lambertian return.
    medium = {'type': 'homogeneous', 'sigma_t': 1., 'albedo': 0., 'emission': 1.}
    scene = _scene(integrator, medium)
    del scene['box']
    scene['sensor']['medium'] = medium
    scene['sensor']['near_clip'] = .01
    scene['sensor']['to_world'] = mi.ScalarTransform4f().look_at(
        origin=[0., 0., .51], target=[0., 0., 0.], up=[0., 1., 0.]).scale(.25)
    scene['wall'] = {'type': 'rectangle', 'bsdf': {'type': 'diffuse', 'reflectance': .5}}
    image = _render(scene, 512)
    np.testing.assert_allclose(image[..., :3].mean(), 1. - .5 * math.exp(-.5), atol=.005)


def test_emission_constraints(variants_all_rgb):
    with pytest.raises(RuntimeError, match='emission_scale'):
        mi.load_dict({'type': 'homogeneous', 'emission': .1, 'emission_scale': -.1})
    with pytest.raises(RuntimeError, match='constant emission'):
        mi.load_dict({'type': 'homogeneous', 'emission': {'type': 'checkerboard'}})
    medium = mi.load_dict({'type': 'homogeneous', 'emission': .3, 'emission_scale': 3.})
    assert medium.has_emission()
    assert not mi.load_dict({'type': 'homogeneous'}).has_emission()
    assert 'emission_scale' in mi.traverse(medium)
    mi_at = mi.MediumInteraction3f()
    assert np.allclose(np.array(medium.eval_emission(mi_at)), .9)
    assert np.allclose(np.array(medium.eval_emission(mi_at, False)), 0.)


def test_no_silent_prb_loss(variant_cuda_ad_rgb):
    scene = mi.load_dict(_scene('prbvolpath', {'type': 'homogeneous', 'emission': .5}))
    # Check the public per-integrator entry point. mi.render wraps the cause
    # in the generic dr.custom error when recording a differentiable render.
    with pytest.raises(RuntimeError, match='cannot replay medium emission'):
        scene.integrator().render(scene, spp=1)


def test_emission_at_volume_limit(variants_all_rgb):
    scene = _scene('volpath', {'type': 'homogeneous', 'sigma_t': .5, 'albedo': .9,
                                'emission': .3}, cycles_lobe_limits=True, volume_max_depth=0)
    # The camera segment is deterministic even in a scattering medium.
    scene['integrator']['max_depth'] = 1
    direct = _render(scene, 32)[..., :3]
    np.testing.assert_allclose(direct, .3 * _length(.5), atol=2e-4)
    # Cycles' zero indirect volume bounces still permits direct scattering.
    # There are no other real interactions in this scene. The entire image
    # must equal an explicit single-scatter control with the same draws.
    scene['integrator']['max_depth'] = 8
    limited = _render(scene, 32)[..., :3]
    scene['integrator'].update(max_depth=2, volume_max_depth=-1)
    control = _render(scene, 32)[..., :3]
    assert np.all(control > direct)
    np.testing.assert_allclose(limited, control, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('integrator', INTEGRATORS)
@pytest.mark.parametrize('filter_type', ('trilinear', 'tricubic'))
def test_independent_emission_and_extinction(variant_cuda_ad_rgb, integrator, filter_type):
    # A hot region outside the absorber exercises the emission sampling
    # floor and the clear channel. Reverse the gradients so a wrong
    # attenuation direction cannot cancel in an integral over the slab.
    extinction = np.asarray([0., 0., 0., .08, .7, .8, .2, 0., 0.])
    emission = np.asarray([0., 0., 1., .24, .04, 0., 0., 0., 0.])
    spectrum = np.asarray([0., .5, 1.2])
    color = np.asarray([.4, .65, 1.])

    def grid(z, rgb):
        v = np.broadcast_to(z[:, None, None, None] * rgb, (len(z), 4, 4, 3))
        return {'type': 'gridvolume', 'grid': mi.VolumeGrid(v.astype('f4').copy()),
                'filter_type': filter_type, 'raw': True, 'accel': False,
                'to_world': mi.ScalarTransform4f().translate([-1, -1, -1]).scale(2.)}

    medium = {'type': 'heterogeneous', 'sigma_t': grid(extinction, spectrum),
              'albedo': 0., 'emission': grid(emission, color),
              'emission_sampling_rate': 1.5}
    scene = _scene(integrator, medium)
    # Independent midpoint quadrature in increasing distance from the
    # front of the cube (the camera is on its positive z side).
    n = 32768
    dx = 2. / n
    z = (1. - (np.arange(n) + .5) / n) * len(extinction) - .5
    r = np.abs(z[:, None] - np.arange(len(extinction)))
    if filter_type == 'trilinear':
        weights = np.maximum(1. - r, 0.)
    else:
        weights = (np.maximum(2. - r, 0.) ** 3 - 4. * np.maximum(1. - r, 0.) ** 3) / 6.
    rho = weights @ extinction
    tau = dx * (np.cumsum(rho) - .5 * rho)
    expected = dx * (((weights @ emission)[:, None] * color)
                     * np.exp(-tau[:, None] * spectrum)).sum(0)
    observed = _render(scene, 512)[..., :3].mean((0, 1))
    np.testing.assert_allclose(observed, expected, atol=.004)
