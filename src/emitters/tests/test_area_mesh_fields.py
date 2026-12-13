"""All proposal paths must evaluate the same triangle's mesh attributes."""

import drjit as dr
import mitsuba as mi
import numpy as np


def test_mesh_field_nonzero_primitive(variant_cuda_ad_rgb):
    props = mi.Properties()
    props["emitter"] = mi.load_dict({
        "type": "area",
        "radiance": {"type": "mesh_attribute", "name": "vertex_color"},
    })
    mesh = mi.Mesh(props)
    p = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                  [2., 0., 0.], [3., 0., 0.], [2., 1., 0.]], dtype=np.float32)
    # Distinguish the primitive and require barycentric interpolation within it.
    colors = p.copy()
    colors[:, 0] *= .25
    colors[:3, 2] = .2
    colors[3:, 2] = .8
    mesh.from_corners(positions=p, corner_vertex=np.arange(6, dtype=np.int32),
                      attrs={"vertex_color": colors})
    scene = mi.load_dict({"type":"scene", "tiles": mesh})
    emitter = scene.emitters()[0]
    it = dr.zeros(mi.Interaction3f)
    it.p = mi.Point3f(1., .25, 2.)
    u = mi.Point2f([.2, .7, .3, .6], [.1, .2, .75, .95])

    def expected(q):
        return mi.Color3f(q.x*.25, q.y, dr.select(q.x > 1., .8, .2))

    ds, weight = emitter.sample_direction(it, u)
    assert dr.all(ds.pdf > 0.)
    assert dr.any(ds.p.x > 1.) and dr.any(ds.p.x < 1.)
    target = expected(ds.p)
    dr.assert_allclose(weight * ds.pdf, target, atol=1.e-5)
    dr.assert_allclose(emitter.eval_direction(it, ds), target, atol=1.e-5)

    si = scene.ray_intersect(mi.Ray3f(it.p, ds.d))
    assert dr.all(si.is_valid())
    dr.assert_allclose(emitter.eval(si), target, atol=1.e-5)

    ray, w = emitter.sample_ray(0., .5, u, mi.Point2f(.5))
    # The triangles have area 1/2 each, with diffuse hemispherical emission.
    dr.assert_allclose(w, expected(ray.o) * dr.pi, atol=1.e-5)
