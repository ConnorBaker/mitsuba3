"""Relative filename resolution and Blender's bottom-up UV convention."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


@pytest.mark.parametrize('interpolation', ['Closest', 'Linear', 'Cubic'])
def test_uv_mapping_and_clip(variant_cuda_ad_rgb, interpolation, tmp_path):
    data = np.zeros((6, 6, 4), dtype=np.float32)
    data[:3, :, 3] = 0.25
    data[3:, :, 3] = 0.75
    path = tmp_path / 'opacity.exr'
    mi.Bitmap(data).write(str(path))
    old = mi.file_resolver()
    resolver = mi.FileResolver(old)
    resolver.prepend(str(tmp_path))
    mi.set_file_resolver(resolver)
    try:
        texture = mi.load_dict({
            'type': 'blender_image', 'filename': path.name,
            'extension': 'CLIP', 'interpolation': interpolation, 'output': 'Alpha',
            'to_uv': mi.ScalarTransform4f().translate([0, 1, 0]).scale([1, -1, 1]),
        })
    finally:
        mi.set_file_resolver(old)
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f([.5, .5, 2], [.25, .75, .5])
    assert dr.allclose(texture.eval_1(si), [.75, .25, 0.0], atol=1e-5)


@pytest.mark.parametrize('interpolation', ['Closest', 'Linear', 'Cubic'])
def test_srgb_straight_color_alpha(variant_cuda_ad_rgb, tmp_path, interpolation):
    # Fully transparent green must contribute neither green nor darkness.
    # Blue tests the truncating integer multiply at partial alpha.
    data = np.array([[[255, 0, 65, 128], [0, 255, 0, 0]]], np.uint8)
    path = tmp_path / 'straight.png'
    mi.Bitmap(data).write(str(path))
    obj = {'type': 'blender_image', 'filename': str(path), 'extension': 'CLIP',
           'interpolation': interpolation, 'output': 'Color', 'unassociate_srgb': True}
    color = mi.load_dict(obj)
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f([.25, .49, -2.], [.5, .5, .5])
    decoded = ((32. / 128. + .055) / 1.055) ** 2.4
    dr.assert_allclose(color.mean(), (1. + decoded) / 6., atol=2e-6)
    dr.assert_allclose(color.eval_3(si),
                       mi.Color3f([1., 1., 0.], 0., [decoded, decoded, 0.]),
                       atol=2e-6)
    with pytest.raises(RuntimeError, match='unassociate_srgb'):
        mi.load_dict({**obj, 'raw': True})


@pytest.mark.parametrize('extension', ['CLIP', 'REPEAT', 'EXTEND', 'MIRROR'])
def test_srgb_straight_color_only(variant_cuda_ad_rgb, tmp_path, extension):
    # An unused Alpha output leaves associated sRGB bytes in the Color path.
    # A hidden green texel cannot contribute to this interpolated value.
    path = tmp_path / 'color.png'
    mi.Bitmap(np.array([[[255, 0, 65, 128], [0, 255, 0, 0]]], np.uint8)).write(str(path))
    obj = {'type': 'blender_image', 'filename': str(path), 'extension': extension,
           'interpolation': 'Linear', 'output': 'Color', 'associate_srgb': True}
    field = mi.load_dict(obj)
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f([.25, .5, .75], .5)
    expected = dr.srgb_to_linear(mi.Color3f([128., 64., 0.], 0., [32., 16., 0.]) / 255.)
    dr.assert_allclose(field.eval_3(si), expected, atol=2.e-6)
    with pytest.raises(RuntimeError, match='associate_srgb'):
        mi.load_dict({**obj, 'unassociate_srgb': True})
