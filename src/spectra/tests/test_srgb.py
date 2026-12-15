import pytest
import drjit as dr
import mitsuba as mi
import numpy as np


def spectral_si():
    si = dr.zeros(mi.SurfaceInteraction3f)
    samples = [450., 550., 600., 650.]
    si.wavelengths = [mi.Float(samples)] if mi.MI_WAVELENGTH_SAMPLES == 1 else samples
    return si


@pytest.mark.parametrize('plugin', ['srgb', 'd65'])
def test01_color_update(variants_all_spectral, plugin):
    """The sRGB color is the authoritative representation of these spectra"""
    si = spectral_si()
    tex = mi.load_dict({'type': plugin, 'color': [0.2, 0.5, 0.8]})

    params = mi.traverse(tex)
    dr.assert_allclose(params['value'], [0.2, 0.5, 0.8])

    params['value'] = mi.Color3f(0.8, 0.5, 0.2)
    params.update()

    # Updating the color re-derives the upsampling coefficients
    ref = mi.load_dict({'type': plugin, 'color': [0.8, 0.5, 0.2]})
    dr.assert_allclose(tex.eval(si), ref.eval(si), atol=1e-5)

    if plugin == 'srgb':
        dr.assert_allclose(tex.eval_3(si), [0.8, 0.5, 0.2])


@pytest.mark.parametrize('plugin', ['srgb', 'd65'])
def test02_forward_ad(variants_all_ad_spectral, plugin):
    """Gradients reach the sRGB color through the spectral upsampling model"""
    si = spectral_si()

    def eval_green(green):
        return mi.load_dict({'type': plugin,
                             'color': [0.2, green, 0.8]}).eval(si)

    tex = mi.load_dict({'type': plugin, 'color': [0.2, 0.5, 0.8]})
    params = mi.traverse(tex)
    dr.enable_grad(params['value'])
    params.update()

    value = tex.eval(si)
    dr.forward(params['value'].y)

    eps = 1e-3
    finite_diff = (eval_green(0.5 + eps) - eval_green(0.5 - eps)) / (2 * eps)
    dr.assert_allclose(dr.grad(value), finite_diff, atol=1e-3)


def test03_fetch_matches_host(variants_vec_spectral):
    """The device implementation of the model agrees with rgb2spec_fetch()"""
    rng = np.random.default_rng(0)
    colors = rng.random((256, 3)).astype(np.float32)
    special = np.array([[0, 0, 0], [1, 1, 1], [0.5, 0.5, 0.5], [0.5, 0.5, 0.3],
                        [0.3, 0.5, 0.5], [0.5, 0.3, 0.5], [1, 0, 0], [0, 1, 1]],
                       dtype=np.float32)
    colors = np.concatenate([colors, special])

    ref = np.array([mi.srgb_model_fetch(mi.ScalarColor3f(c)) for c in colors])
    dev = np.array(mi.srgb_model_fetch(mi.Color3f(*colors.T))).T

    assert np.allclose(ref, dev, rtol=1e-5, atol=1e-5)


def test04_replay_symbolic_upsampling(variants_vec_spectral):
    """A recorded symbolic call can rebind the shared RGB2Spec tables."""
    state = mi.srgb_model_freeze_state()

    def sample(index, colors):
        def first(c):
            return mi.srgb_model_fetch(c)

        def second(c):
            return mi.srgb_model_fetch(mi.Color3f(c[2], c[0], c[1]))

        return dr.switch(index, [first, second], colors, mode="symbolic")

    replay = dr.freeze(sample, state_fn=lambda *_: state)
    index = mi.UInt32([0, 1])
    dr.make_opaque(index)
    expected = []
    for red in (0.2, 0.5, 0.7):
        colors = mi.Color3f(mi.Float([red, 0.9]), mi.Float([0.3, 0.4]), mi.Float([0.8, 0.2]))
        dr.make_opaque(colors)
        reference = sample(index, colors)
        result = replay(index, colors)
        dr.assert_allclose(result, reference, rtol=1e-6, atol=1e-6)
        expected.append(np.array(reference))
    assert replay.n_recordings == 1
    assert not np.array_equal(expected[0], expected[-1])
