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
