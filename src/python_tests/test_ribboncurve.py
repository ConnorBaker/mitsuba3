"""GPU intersections of camera-facing hair strips, including close-approach rays."""

import struct

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def _ribbons(tmp_path, strands, **kwargs):
    assert mi.variant() == 'cuda_ad_rgb' and dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    path = str(tmp_path / 'strands.packed')
    points = np.concatenate([np.asarray(controls, np.float32) for controls in strands])
    offsets = np.cumsum([0] + [len(keys) for keys in strands], dtype=np.uint32)
    file = mi.PackedFile(path)
    file.begin('test')
    file.stream().write(struct.pack('<4sIII', b'CURV', 1, len(strands), len(points)))
    file.write_array(offsets.tobytes())
    file.write_array(points.tobytes())
    file.close()
    shape = dict(type='ribboncurve', filename=path, **kwargs)
    return mi.load_dict(dict(type='scene', shape=shape))


@pytest.mark.parametrize('steps', [1, 2, 4, 8, 16])
def test_strip(variant_cuda_ad_rgb, tmp_path, steps):
    scene = _ribbons(tmp_path, [
        [(-1, 0, 0, .2), (1, 0, 0, .2)],
        [(2, 0, 0, .1), (3, 0, 0, .1)],
    ], steps=steps)
    shape = scene.shapes()[0]
    assert shape.primitive_count() == 2
    v = mi.Float([-.9, -.6, 0., .45, .7, .92, 1.01])
    ray = mi.Ray3f(mi.Point3f(0, .2 * v, -3), mi.Vector3f(0, 0, 2))
    si = scene.ray_intersect(ray)
    inside = dr.abs(v) < 1.
    assert dr.all(si.is_valid() == inside)
    assert dr.all(scene.ray_test(ray) == inside)
    assert dr.allclose(dr.select(inside, si.t, 1.5), 1.5)
    assert dr.allclose(dr.select(inside, si.uv.x, .5), .5)
    assert dr.allclose(dr.select(inside, si.uv.y, v), v, atol=3e-6)
    geometric = mi.Normal3f(0, 0, -1)
    shaded = mi.Normal3f(0, v, -dr.safe_sqrt(1 - v * v))
    assert dr.allclose(dr.select(inside, si.n, geometric), geometric)
    assert dr.allclose(dr.select(inside, si.sh_frame.n, shaded), shaded, atol=3e-6)
    # A round tube hits earlier than a flat strip, even at its center.
    ray.maxt = 1.49
    assert not dr.any(scene.ray_test(ray))


def test_bounds_and_self_hits(variant_cuda_ad_rgb, tmp_path):
    # The middle interval bows past y=1. It cannot be boxed using endpoints alone.
    scene = _ribbons(tmp_path, [[
        (-2, 0, 0, .03), (-1, 1, 0, .03), (1, 1, 0, .03), (2, 0, 0, .03),
    ]], steps=4)
    shape = scene.shapes()[0]
    assert shape.bbox().max.y > 1.15
    assert shape.bbox(1).max.y > 1.15
    ray = mi.Ray3f(mi.Point3f(0, 1.125, [-1, -.04, -.061]), mi.Vector3f(0, 0, 1))
    si = scene.ray_intersect(ray)
    np.testing.assert_array_equal(np.array(si.is_valid()), [True, False, True])
    assert dr.all(dr.select(si.is_valid(), si.prim_index, 1) == 1)
    np.testing.assert_allclose(np.array(si.uv.x)[[0, 2]], .5, atol=1e-5)


def test_faces_each_ray(variant_cuda_ad_rgb, tmp_path):
    scene = _ribbons(tmp_path, [[(-1, 0, 0, .2), (1, 0, 0, .2)]])
    direction = mi.Vector3f([0, 0, 0, 0], [1, -1, 0, 0], [0, 0, 1, -1])
    ray = mi.Ray3f(mi.Point3f(-direction), direction)
    si = scene.ray_intersect(ray)
    assert dr.all(si.is_valid())
    assert dr.allclose(si.t, 1.)
    assert dr.allclose(si.n, -direction)
    assert dr.allclose(si.sh_frame.n, -direction)


def test_root_generated_and_point_object_coordinates(variant_cuda_ad_rgb, tmp_path):
    scene = _ribbons(tmp_path, [
        [(-1, 0, 0, .2), (0, 0, 0, .2), (1, 0, 0, .2)],
        [(1.5, 0, 0, .2), (3, 0, 0, .2)],
    ], to_object=mi.ScalarTransform4f().translate([1, 0, 0]),
       generated_scale=mi.ScalarVector3f(.25, 1., 0.),
       generated_offset=mi.ScalarVector3f(.1, .5, .5))
    x = mi.Float([-.7, .5, 2.1])
    si = scene.ray_intersect(mi.Ray3f(mi.Point3f(x, 0, -2), mi.Vector3f(0, 0, 1)))
    assert dr.all(si.is_valid())
    local = si.shape.eval_attribute_3('vertex_hsr_object', si)
    generated = si.shape.eval_attribute_3('vertex_hsr_generated', si)
    assert dr.allclose(local, mi.Vector3f(x + 1, 0, 0))
    assert dr.allclose(generated, mi.Vector3f([.1, .1, .725], .5, .5))


@pytest.mark.parametrize('points,kwargs,reason', [
    ([(0, 0, 0, .2)], {}, 'at least two'),
    ([(0, 0, 0, .2), (1, 0, 0, -.1)], {}, 'nonnegative'),
    ([(0, 0, 0, .2), (1, 0, 0, .1)], {'steps': 3}, 'steps'),
])
def test_invalid(variant_cuda_ad_rgb, tmp_path, points, kwargs, reason):
    with pytest.raises((RuntimeError, ValueError), match=reason):
        _ribbons(tmp_path, [points], **kwargs)
