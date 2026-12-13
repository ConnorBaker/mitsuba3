"""Controls sampled at the same locations in Cycles 5.3.1."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _field(channel, **params):
    return mi.load_dict({
        'type': 'blender_radial_tiling', 'channel': channel,
        'vector': {'type': 'blender_geometry', 'channel': 'Position'}, **params,
    })


@pytest.mark.parametrize('sides,rounding,expected', [
    (2.25, .5, [.544224441, -.210045993, 1., 3.00014663, 4.18879032]),
    (3.5, .5, [.287203223, -.0847284794, 2., .964556098, 4.48798943]),
    (4., -.4, [-.622181177, -.269864261, 3., 1., 5.497787]),
    (7.75, 1., [.333014578, -.0407254696, 5., .405366808, 4.45903492]),
])
def test_radial_tiling(variant_cuda_ad_rgb, sides, rounding, expected):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f(.07633538458423672, -.9562324888667759, 9.)
    fields = [_field('Segment ' + channel, sides=sides, roundness=rounding)
              for channel in ('Coordinates', 'Width', 'Rotation')]
    idx = _field('Segment ID', sides=sides)
    mapped = fields[0].eval_3(si, True)
    actual = [mapped.x, mapped.y, idx.eval_1(si, True),
              fields[1].eval_1(si, True), fields[2].eval_1(si, True)]
    np.testing.assert_allclose([float(v[0]) for v in actual], expected, atol=4.e-6)
    assert float(mapped.z[0]) == 0.
    assert 'roundness.value' in mi.traverse(fields[0])


def test_degenerate_radial_tiling(variant_cuda_ad_rgb):
    si = dr.zeros(mi.SurfaceInteraction3f, 3)
    si.p = mi.Point3f(mi.Float([0., .3, 1.]), mi.Float([0., .5, 0.]), 0.)
    normal = _field('Segment Coordinates', sides=2., normalize=True)
    singular = _field('Segment Coordinates', sides=2., normalize=True, roundness=.7)
    actual = singular.eval_3(si, True)
    assert dr.all(dr.isfinite(actual), axis=None)
    dr.assert_allclose(actual, normal.eval_3(si, True))
    assert float(actual.x[0]) == .5


def test_wavelength_bounds_and_interpolation(variant_cuda_ad_rgb):
    field = mi.load_dict({
        'type': 'blender_wavelength',
        'nanometers': {'type': 'blender_geometry', 'channel': 'Position'},
        'from_xyz': mi.ScalarTransform4f(),
    })
    si = dr.zeros(mi.SurfaceInteraction3f, 6)
    si.p = mi.Point3f(mi.Float([375., 380., 522.25, 550., 630., 780.]))
    ref = np.array([[0., 0., 0.], [.0014, 0., .0065], [.0841350332, .74744004, .06879498],
                    [.4334, .995, .0087], [.6424, .265, 0.], [0., 0., 0.]]) / 2.52
    np.testing.assert_allclose(np.asarray(field.eval_3(si, True)).T, ref, atol=2.e-6)
    np.testing.assert_allclose(np.asarray(field.eval_1(si, True)), ref[:, 1], atol=2.e-6)
    assert field.is_spatially_varying()
