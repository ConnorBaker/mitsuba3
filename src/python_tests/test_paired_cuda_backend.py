"""A device-side ray confirms that the paired build can trace geometry."""

import drjit as dr
import mitsuba as mi


def test_cuda_intersection(variant_cuda_ad_rgb):
    _intersection('cuda_ad_rgb')


def test_cuda_spectral_intersection(variant_cuda_ad_spectral):
    _intersection('cuda_ad_spectral')


def test_cuda_polarized_intersection(variant_cuda_ad_spectral_polarized):
    _intersection('cuda_ad_spectral_polarized')


def _intersection(variant):
    assert mi.variant() == variant
    assert dr.has_backend(dr.JitBackend.CUDA)
    assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    scene = mi.load_dict({'type': 'scene', 'shape': {'type': 'sphere'}})
    ray = mi.Ray3f(mi.Point3f(0., 0., -3.), mi.Vector3f(0., 0., 1.))
    si = scene.ray_intersect(ray)
    assert dr.backend_v(si.t) == dr.JitBackend.CUDA
    assert dr.all(si.is_valid())
    dr.assert_allclose(si.t, 2., atol=2e-6)
