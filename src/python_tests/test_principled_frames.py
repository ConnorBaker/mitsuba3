"""Mapped base and coat normals must request the mesh's UV tangent basis."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


@pytest.mark.parametrize('slot', ['normalmap', 'clearcoat_normalmap'])
def test_mirrored_tangent_basis(variant_cuda_ad_rgb, slot):
    params = {'type': 'blender_principled', 'clearcoat': .5}
    assert not mi.has_flag(mi.load_dict(params).flags(), mi.BSDFFlags.NormalMapped)
    params[slot] = {'type': 'rgb', 'value': [.75, .5, 1.]}
    bsdf = mi.load_dict(params)
    assert mi.has_flag(bsdf.flags(), mi.BSDFFlags.NormalMapped)
    mesh = mi.Mesh('flipped')
    mesh.from_corners(
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
        corner_vertex=np.arange(3, dtype=np.int32),
        texcoords=np.array([[0, 0], [0, 1], [1, 0]], np.float32))
    mesh.set_bsdf(bsdf)
    scene = mi.load_dict({'type': 'scene', 'surface': mesh})
    si = scene.ray_intersect(mi.Ray3f(mi.Point3f(.25, .25, 1), mi.Vector3f(0, 0, -1)))
    assert dr.all(si.is_valid() & si.frame_flipped)
    dr.assert_allclose(si.sh_frame.s, [0, 1, 0], atol=2e-4)
    dr.assert_allclose(si.sh_frame.t, [1, 0, 0], atol=2e-4)
