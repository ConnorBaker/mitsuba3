"""Regression coverage for live octave lengths and differentiated CUDA noise."""
import drjit as dr
import mitsuba as mi
import numpy as np


def _field(detail, distortion):
    return mi.load_dict({
        'type': 'noise_texture', 'dimensions': 3, 'channel': 'color',
        'detail': detail, 'distortion': distortion,
        'vector': {'type': 'texture_coordinate', 'channel': 'Object'},
    })


def _points():
    lane = dr.arange(mi.UInt32, 2048)
    x = mi.Float(lane) * .0187 - 14.34
    return mi.Point3f(x, dr.sin(x), dr.cos(2 * x)), lane % 7 != 0


def _evaluate(pointer, points, active):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = points
    return pointer.eval_3(si, active)


def test_noise_edited_frozen_field(variant_cuda_ad_rgb):
    field = _field(1.25, 0.)
    params = mi.traverse(field)
    pointer = mi.FieldPtr(field)
    points, active = _points()

    @dr.freeze(state_fn=lambda *_: pointer)
    def evaluate(points, active):
        return _evaluate(pointer, points, active)

    with dr.suspend_grad():
        for detail, distortion in [(1.25, 0.), (6.875, .75), (0., .75), (15., 0.), (1.25, 0.)]:
            params['detail.value'] = mi.Float(detail)
            params['distortion.value'] = mi.Float(distortion)
            params.update()
            sample = evaluate(dr.opaque(points), dr.opaque(active))
            reference = _evaluate(_field(detail, distortion), points, active)
            delta = dr.select(active, sample - reference, 0.)
            np.testing.assert_allclose(np.asarray(delta), 0., atol=2e-6)
    assert evaluate.n_recordings == 1


def test_noise_dispatch_ad(variant_cuda_ad_rgb):
    points, active = _points()

    def directional_derivative(forward):
        field = _field(1.25, .25)
        pointer = mi.FieldPtr(field)
        params = mi.traverse(field)
        names = ('detail.value', 'distortion.value', 'roughness.value', 'lacunarity.value')
        for name, value in zip(names, (1.25, .25, .517, 1.967)):
            var = mi.Float(value)
            dr.enable_grad(var)
            params[name] = var
        params.update()
        variables = [params[name] for name in names]
        values = _evaluate(pointer, points, active)
        loss = dr.mean(values.x + .5 * values.y + .25 * values.z)
        if forward:
            for var in variables:
                dr.set_grad(var, 1.)
            return float(dr.forward_to(loss)[0])
        dr.backward(loss)
        return sum(float(dr.grad(var)[0]) for var in variables)

    fwd = directional_derivative(True)
    rev = directional_derivative(False)
    assert abs(fwd) > 1e-5
    np.testing.assert_allclose(fwd, rev, atol=5e-5, rtol=1e-4)
