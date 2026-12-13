"""Static, camera-facing Catmull-Rom strands for the CUDA Blender bridge.

Each segment is a custom OptiX primitive. The scalar work reads CURV entries and
bounds them for the acceleration structure. Dr.Jit traces the strip intersection
and shading code on the device. Positions and radii are in world units.
"""

import drjit as dr
import mitsuba as mi

from .textures._base import TextureBase
from .textures.texture_coordinate import _rows


class _Coordinate(TextureBase):
    """Object coordinates at the hit, or Generated at the first key of its strand."""

    def __init__(self, to_object, generated=None):
        super().__init__(mi.Properties())
        self.to_object = to_object
        self.generated = generated

    def eval_3(self, si, active=True):
        if self.generated is None:
            return mi.Vector3f(self.to_object @ mi.Point3f(si.p))
        roots, indices, scale, offset = self.generated
        index = dr.gather(mi.UInt32, indices, si.prim_index, active)
        p = dr.gather(mi.Point3f, roots, index, active)
        return dr.fma(mi.Vector3f(self.to_object @ p), scale, offset)

    def eval_color3(self, si, active=True):
        return mi.Color3f(self.eval_3(si, active))

    def is_spatially_varying(self):
        return True

    def to_string(self):
        return 'RibbonCoordinate[]'


def _segments(points, offsets):
    """Turn each interval into four key indices with constant endpoint extension."""
    import numpy as np

    if (len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(points)
            or np.any(np.diff(offsets.astype(np.int64)) < 2)):
        raise ValueError("Expected at least two points per ribbon")
    if not np.isfinite(points).all() or np.any(points[:, 3] < 0):
        raise ValueError("Expected finite positions and nonnegative radii")

    edges = np.ones(len(points), bool)
    edges[offsets[1:] - 1] = False
    i = np.flatnonzero(edges).astype(np.uint32)
    # Previous and following *segments* exist exactly where the point
    # on that side did not end a strand. Avoid reading before the first.
    first = np.where((i != 0) & edges[np.maximum(i, 1) - 1], i - 1, i)
    last = np.where(edges[i + 1], i + 2, i + 1)
    return first, i, i + 1, last


def _bounds(points, keys):
    """Enclose each thickened cubic in the hull of its four Bézier controls."""
    import numpy as np

    a, b, c, d = keys
    left, right = points[b], points[c]
    controls = (left, right, left + (right - points[a]) / 6,
                right - (points[d] - left) / 6)
    lo, hi = left[:, :3].copy(), left[:, :3].copy()
    for control in controls:
        width = np.abs(control[:, 3:4])
        np.minimum(lo, control[:, :3] - width, out=lo)
        np.maximum(hi, control[:, :3] + width, out=hi)
    pad = 8 * np.finfo(np.float32).eps * np.maximum(1, np.maximum(np.abs(lo), np.abs(hi)))
    lo -= pad
    hi += pad
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("Non-finite ribbon bounds")
    return lo, hi


def _unit(v):
    norm = dr.squared_norm(v)
    return v * dr.rsqrt(dr.select(norm > 0, norm, 1.))


def _cubic(curve, u):
    """Cubic Hermite interpolation with centered endpoint derivatives."""
    a, b, c, d = curve
    start, end = .5 * (c - a), .5 * (d - b)
    # Use endpoint differences so translating a strand leaves its tangent stable.
    delta = c - b
    q = 3 * delta - 2 * start - end
    p = end + start - 2 * delta
    return b + u * (start + u * (q + u * p)), start + u * (2 * q + 3 * u * p)


def _xyz(v):
    return mi.Vector3f(v.x, v.y, v.z)


def _strip_vertex(p, tangent, chord, threshold):
    direction = dr.select(dr.max(dr.abs(_xyz(tangent))) < threshold, _xyz(chord), _xyz(tangent))
    offset = _unit(mi.Vector2f(direction.y, -direction.x)) * dr.maximum(p.w, 0)
    center = mi.Vector2f(p.x, p.y)
    return center + offset, center - offset


def _area(a, b):
    return a.x * b.y - a.y * b.x


def _quad(start, end):
    """Barycentrics at the projected ray on either side of the strip diagonal."""
    a, d = start
    b, c = end
    flip = _area(d, b) > 0
    origin = dr.select(flip, c, a)
    along = dr.select(flip, d, b) - origin
    across = dr.select(flip, b, d) - origin
    area = _area(along, across)
    inv_area = dr.rcp(dr.select(area > 0, area, 1.))
    u = _area(across, origin) * inv_area
    v = _area(origin, along) * inv_area
    inside = (area > 0) & (u >= 0) & (v >= 0)
    return inside, dr.select(flip, 1 - u, u), dr.select(flip, 1 - v, v)


class RibbonCurve(mi.Shape):
    """Read a packed curve entry. Emitter sampling and moving control points are unsupported."""

    def __init__(self, props):
        import numpy as np
        super().__init__(props)
        if self.is_emitter() or 'to_world' in props:
            raise ValueError("Ribbon curves require non-emissive, world-space points")
        if 'filename' not in props:
            raise ValueError("Ribbon curves require a packed curve filename")
        self.steps = props.get('steps', 4)
        if type(self.steps) is not int or self.steps not in (1, 2, 4, 8, 16):
            raise ValueError("Ribbon steps must be 1, 2, 4, 8 or 16")
        file = mi.PackedFile.open(str(mi.file_resolver().resolve(str(props.get('filename')))))
        entry = file.entry(props.get('index', 0))
        if entry.read(4) != b'CURV' or entry.read_uint32() != 1:
            raise ValueError("Expected a version 1 CURV entry for ribbon curves")
        n, m = entry.read_uint32(), entry.read_uint32()
        offsets = np.frombuffer(entry.read_array((n + 1) * 4), dtype='<u4')
        points = np.frombuffer(entry.read_array(m * 16), dtype='<f4').reshape(-1, 4)
        keys = _segments(points, offsets)
        self.lo, self.hi = _bounds(points, keys)
        self.bounds = mi.ScalarBoundingBox3f(self.lo.min(axis=0), self.hi.max(axis=0))
        self.indices = tuple(mi.UInt32(k) for k in keys)
        self.points = mi.Vector4f(np.ascontiguousarray(points.T))
        dr.make_opaque(self.indices, self.points)
        # Blender's particle curves use one Generated position per strand.
        # Keep these as ordinary surface fields so shared mesh materials
        # can query the same attributes on either kind of shape.
        if 'to_object' in props:
            transform = mi.Transform4f(_rows(props.get('to_object')))
            self.add_texture_attribute('vertex_hsr_object', _Coordinate(transform))
            if 'generated_scale' in props:
                scale = mi.Vector3f(*map(float, props.get('generated_scale')))
                offset = mi.Vector3f(*map(float, props.get('generated_offset')))
                roots = mi.Point3f(np.ascontiguousarray(points[offsets[:-1], :3].T))
                owner = mi.UInt32(np.repeat(np.arange(n, dtype=np.uint32),
                                            np.diff(offsets).astype(np.int64) - 1))
                dr.make_opaque(roots, owner)
                generated = _Coordinate(transform, (roots, owner, scale, offset))
                self.add_texture_attribute('vertex_hsr_generated', generated)
        self.initialize()

    def primitive_count(self):
        return len(self.lo)

    def bbox(self, prim_index=None):
        if prim_index is None:
            return self.bounds
        return mi.ScalarBoundingBox3f(self.lo[prim_index], self.hi[prim_index])

    def _controls(self, idx, active):
        return [dr.gather(mi.Vector4f, self.points, dr.gather(mi.UInt32, key, idx, active), active)
                for key in self.indices]

    def ray_intersect_preliminary(self, ray, prim_index=0, active=True):
        # Each ray sees a different strip. Work in a transverse orthonormal basis.
        speed = dr.norm(ray.d)
        inv = dr.rcp(dr.select(speed > 0, speed, 1.))
        z = ray.d * inv
        x, y = mi.coordinate_system(z)

        def project(key):
            offset = _xyz(key) - ray.o
            return mi.Vector4f(dr.dot(x, offset), dr.dot(y, offset),
                               dr.dot(z, offset) * inv, key.w)

        curve = [project(p) for p in self._controls(prim_index, active)]
        magnitude = dr.maximum(dr.maximum(dr.abs(curve[0]), dr.abs(curve[1])),
                               dr.maximum(dr.abs(curve[2]), dr.abs(curve[3])))
        threshold = dr.max(magnitude) * (4 * 2**-23)
        p, tangent = _cubic(curve, 0.)
        found = mi.Bool(False)
        distance, u, v = mi.Float(dr.inf), mi.Float(0), mi.Float(0)
        for i in range(self.steps):
            q, derivative = _cubic(curve, (i + 1) / self.steps)
            if i == 0:
                start = _strip_vertex(p, tangent, q - p, threshold)
            end = _strip_vertex(q, derivative, q - p, threshold)
            inside, f, g = _quad(start, end)
            t = dr.lerp(p.z, q.z, f)
            # Reject self hits within two local radii, also for non-unit rays.
            accept = (active & ~found & inside & (speed > 0) & (t <= ray.maxt)
                      & (t > 2 * dr.maximum(dr.lerp(p.w, q.w, f), 0) * inv))
            distance = dr.select(accept, t, distance)
            u = dr.select(accept, (i + f) / self.steps, u)
            v = dr.select(accept, dr.clip(2 * g - 1, -1, 1), v)
            found |= accept
            p, start = q, end

        pi = dr.zeros(mi.PreliminaryIntersection3f)
        pi.valid, pi.t, pi.prim_index = found, distance, prim_index
        pi.prim_uv = mi.Vector2f(u, v)
        return pi

    def ray_test(self, ray, prim_index=0, active=True):
        return self.ray_intersect_preliminary(ray, prim_index, active).valid

    def compute_surface_interaction(self, ray, pi, ray_flags, active):
        # The flat strip faces the eye. A round cross-section sets only the
        # shading frame, with the signed width coordinate as its sine.
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.t = dr.select(active, pi.t, dr.inf)
        t = dr.select(active, pi.t, 0.)
        si.p = ray(t)
        si.n = -_unit(ray.d)
        si.p_err = dr.dot(dr.abs(si.n), dr.abs(ray.o) + dr.abs(ray.d * t)) * mi.math.PositionEpsilon
        si.uv = dr.select(active, pi.prim_uv, mi.Vector2f(0))
        _, tangent = _cubic(self._controls(pi.prim_index, active), si.uv.x)
        si.dp_du = _xyz(tangent)
        si.dp_dv = dr.cross(si.dp_du, si.n)
        side = _unit(si.dp_dv)
        center = _unit(dr.cross(side, si.dp_du))
        sine = si.uv.y
        rounded = _unit(side * sine + center * dr.safe_sqrt(1 - dr.square(sine)))
        si.sh_frame.n = dr.select(dr.squared_norm(rounded) > 0, rounded, si.n)
        si.sh_frame.s = si.dp_du
        si.prim_index = pi.prim_index
        si.shape = pi.shape
        return si

    def to_string(self):
        return f'RibbonCurve[segments={self.primitive_count()}, steps={self.steps}]'


if mi.variant() and mi.variant().startswith('cuda_'):
    mi.register_shape('ribboncurve', RibbonCurve)
