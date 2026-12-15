"""A jittered camera sample must retain its full-pixel bump footprint."""

import drjit as dr
import mitsuba as mi


def test01_cone_scale_accumulates(variants_all_rgb):
    r = mi.Ray3f([0, 0, 0], [0, 0, 1])
    dr.assert_allclose(r.cone.scale_factor, 1)
    r.cone = r.cone.scale(0.5).scale(0.25)
    dr.assert_allclose(r.cone.scale_factor, 0.125)


def test02_scale_survives_struct_traversal(variants_vec_rgb):
    assert "cone" in mi.Ray3f.DRJIT_STRUCT
    assert "scale_factor" in mi.RayCone.DRJIT_STRUCT
    a = mi.Ray3f([0, 0, 0], [0, 0, 1])
    b = mi.Ray3f(a)
    a.cone = a.cone.scale(0.25)
    b.cone = b.cone.scale(0.5)
    out = dr.select(mi.Bool([True, False]), a, b)
    dr.assert_allclose(out.cone.scale_factor, [0.25, 0.5])


def test03_bump_uses_full_pixel_radius(variants_vec_rgb):
    from mitsuba.python.plugins.textures.bump import Bump
    bump = Bump(mi.Properties())
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.dp_du, si.dp_dv = mi.Vector3f(2, 0, 0), mi.Vector3f(0, 3, 0)
    # The two columns produce world diameters 10 and 6. Scale each
    # down independently of the texel fallback used for zero cones.
    for scale in (1., 0.5, 0.0625):
        si.footprint = mi.Matrix2f([[3, 0], [8 / 3, 2]]) * scale
        si.footprint_scale = scale
        dr.assert_allclose(bump._radius(si), 8)
    si.footprint = mi.Matrix2f(0.)
    dr.assert_allclose(bump._radius(si), 2.5 / 256)

def test04_bump_undoes_projection_on_a_slanted_surface(variants_vec_rgb):
    from mitsuba.python.plugins.textures.bump import Bump

    # The compact Cycles differential travels along the ray. The UV ellipse
    # lengthens towards grazing incidence, even when the cone stays fixed.
    bump = Bump(mi.Properties())
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(mi.Normal3f(0, .6, .8))
    si.t = 5
    dx = mi.Float([0., .6, .8, .96])
    ray = mi.Ray3f(mi.Point3f(0, 0, 0), mi.Vector3f(dx, 0, -dr.sqrt(1 - dx * dx)))
    si.wi = si.to_local(-ray.d)
    for scale in (1., .125):
        ray.cone = mi.RayCone(.2, .03).scale(scale)
        for u, v in [((1, 0, 0), (0, 1, 0)), ((2, .5, 0), (.5, -3, 0))]:
            si.dp_du, si.dp_dv = mi.Vector3f(*u), mi.Vector3f(*v)
            si.compute_footprint(ray)
            dr.assert_allclose(bump._radius(si), .2 + 5 * .03, atol=1e-6)
