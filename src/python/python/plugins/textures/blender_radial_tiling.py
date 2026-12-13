# SPDX-FileCopyrightText: 2024-2025 Blender Authors
# SPDX-License-Identifier: Apache-2.0
"""Dr.Jit implementation of Cycles' kernel/svm/radial_tiling_shared.h.

The closing segment of a fractional polygon has its own bisector and
arc. Work in the corresponding local sector and share the line and
rounded-corner calculations. See ../../ad/bsdfs/tables/LICENSE-sheen.txt.
"""

import math

import drjit as dr
import mitsuba as mi

from ._base import TextureBase


def _ratio(x, y):
    return x / dr.select(y != 0., y, 1.)


def _extent(h, half, bevel, rounding):
    slope = (1. - rounding) * bevel
    return h * dr.tan(half - bevel) + slope * (.5 * h + .5) + rounding * bevel


def _arc_coordinate(r, h, half, bevel, rounding, distance, normalize):
    """Blend the rounded cap and its straight tangent in arc length."""
    sweep = bevel - dr.abs(distance)
    slope = (1. - rounding) * bevel
    normal = r * dr.cos(half - bevel)
    tangent = r * dr.sin(half - bevel)
    u = tangent + dr.select(
        sweep < slope,
        normal * sweep + .5 * (1. - normal) * _ratio(dr.square(sweep), slope),
        .5 * slope * (normal - 1.) + sweep,
    )
    if normalize:
        den = _extent(h, half, bevel, rounding)
        rim = tangent + .5 * slope * (normal + 1.) + rounding * bevel
        u = _ratio(u, dr.lerp(den, rim, _ratio(sweep, bevel)))
    return u


def _intersection(angle, x, y, radius):
    # Project the centre onto the ray and solve for its far intersection.
    # The perpendicular distance form avoids subtracting large squared
    # lengths for a small fillet near a nearly flat polygon.
    s, c = dr.sincos(angle)
    return s * y + c * x + dr.sqrt(dr.maximum(
        0., dr.square(radius) - dr.square(s * x - c * y)))


def radial_tiling(x, y, sides, rounding, normalize):
    n = dr.maximum(2., sides)
    b = dr.clip(rounding, 0., 1.)
    # A two-sided polygon has no finite fillet center. Use the straight
    # limit on degenerate lanes, which the exporter marks as a scene loss.
    b = dr.select((n == 2.) & (b < 1.), 0., b)
    r = dr.sqrt(dr.square(x) + dr.square(y))
    theta = dr.atan2(y, x)
    polar = dr.select(y < 0., theta + math.tau, theta)
    a = math.pi / n
    step = 2. * a
    start = dr.floor(polar / step) * step
    phi = polar - start
    regular = n == dr.floor(n)
    full = regular & (b == 1.)
    tail = dr.select(regular, .5 * a, math.pi - dr.floor(n) * a)
    tail_start = math.tau - 2. * tail
    stretch = dr.cos(a) / dr.cos(tail)
    bevel = a - dr.atan((1. - b) * dr.tan(a))
    end_bevel = tail - dr.atan((1. - b) * dr.tan(tail))

    # Center of the last fillet. Its outer tangent also shortens or
    # extends the first and penultimate straight sections.
    radius = b * _ratio(dr.tan(tail), dr.tan(.5 * (a + tail)))
    adjacent = dr.cos(tail - end_bevel)
    cx = dr.cos(end_bevel) / adjacent - radius * dr.cos(tail)
    cy = radius * dr.sin(tail) - dr.sin(end_bevel) / adjacent
    outer = dr.atan(_ratio(cy + radius * dr.sin(a), cx + radius * dr.cos(a)))
    outer_round = 1. - _ratio(dr.tan(a - outer), dr.tan(a))
    has_tail = ~regular & (b != 0.)
    joint = has_tail & ((polar < outer) | (polar >= tail_start - outer))
    neighbor = (polar >= tail_start - a) | (polar < a)
    end_line = (polar >= tail_start + end_bevel) & (polar < math.tau - end_bevel)
    signed = dr.select((polar >= tail_start - outer) & (polar < math.tau - tail),
                       -(theta + 2. * tail), theta)
    end_arc = joint & ~end_line
    last = dr.select(b == 0., ~regular & (polar >= tail_start),
                     joint & (end_line | (signed < 0.)))
    arc = ((phi >= step - bevel) | (phi < bevel)) & (b != 0.)
    arc &= ~joint & ~(has_tail & ((polar >= tail_start - bevel) | (polar < bevel)))

    half = dr.select(last, tail, a)
    ratio = dr.select(last, stretch, 1.)
    angle = start + half
    width = _extent(dr.rcp(ratio), half, dr.select(last, end_bevel, bevel), b) * ratio
    width = dr.select((n == 2.) & (b == 0.), 0., width)
    # Width at the unit circle is defined by the ordinary segment even
    # where the coordinate normalization uses a closing joint.
    shorten = has_tail & dr.select(joint, ~last, neighbor & ~arc)
    local_bevel = dr.select(shorten, outer, dr.select(last, end_bevel, bevel))
    local_round = dr.select(shorten, outer_round, b)
    line_h = r * dr.cos(half - phi)
    line_u = line_h * dr.tan(dr.abs(half - phi))
    if normalize:
        den = _extent(line_h, half, local_bevel, local_round)
        line_u = dr.select(n == 2., line_u, _ratio(line_u, den))

    d = dr.select(phi > a, phi - step, phi)
    cap = _intersection(d, (1. - b) / dr.cos(a), 0., b)
    closing = _intersection(signed, cx, cy, radius)
    cap_h = _ratio(r, dr.select(end_arc, closing, cap))
    # On the ordinary side of the final fillet only the height is stretched.
    scale = dr.select(end_arc, stretch, ratio)
    h = dr.select(arc | end_arc, scale * cap_h, ratio * line_h)
    arc_u = _arc_coordinate(r, _ratio(scale * cap_h, ratio), half, local_bevel,
                            local_round, dr.select(end_arc, signed, d), normalize)
    u = dr.select(arc | end_arc, arc_u, line_u)
    u = dr.select(phi < half, -u, u)
    if not normalize:
        u *= ratio
    delta = phi - a
    u = dr.select(full, delta / a if normalize else delta, u)
    h = dr.select(full, r, h)
    width = dr.select(full, a, width)
    u = dr.select((x == 0.) & (y == 0.), 0., u)
    return mi.Vector4f(.5 * u + .5 if normalize else u, h if normalize else h - 1.,
                       width, angle)


class BlenderRadialTiling(TextureBase):
    """Segment coordinates, index, width or rotation from an XY vector."""

    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized:
            raise ValueError('blender_radial_tiling requires a JIT RGB variant')
        self.channel = props.get('channel', 'Segment Coordinates')
        if self.channel not in ('Segment Coordinates', 'Segment ID',
                                'Segment Rotation', 'Segment Width'):
            raise ValueError(f'Unsupported radial tiling output {self.channel!r}')
        self.vector = props.get_unbounded_texture('vector', 0.)
        self.sides = props.get_unbounded_texture('sides', 5.)
        self.normalize = props.get('normalize', False)
        self.roundness = (props.get_unbounded_texture('roundness', 0.)
                          if self.channel != 'Segment ID' else None)

    def eval_3(self, si, active=True):
        p = self.vector.eval_3(si, active)
        n = self.sides.eval_1(si, active)
        if self.channel == 'Segment ID':
            a = dr.atan2(p.y, p.x) / math.tau + dr.select(p.y < 0., 1., 0.)
            return mi.Color3f(dr.floor(dr.maximum(n, 2.) * a))
        b = self.roundness.eval_1(si, active)
        v = radial_tiling(p.x, p.y, n, b, self.normalize)
        if self.channel == 'Segment Coordinates':
            return mi.Color3f(v.x, v.y, 0.)
        return mi.Color3f(v.z if self.channel == 'Segment Width' else v.w)

    def eval_color3(self, si, active=True):
        return self.eval_3(si, active)

    def eval_1(self, si, active=True):
        v = self.eval_3(si, active)
        return v.x if self.channel != 'Segment Coordinates' else (v.x + v.y) / 3.

    def traverse(self, cb):
        for name in ('vector', 'sides', 'roundness'):
            field = getattr(self, name)
            if field is not None:
                cb.put(name, field, mi.ParamFlags.Differentiable)

    def is_spatially_varying(self):
        return any(f.is_spatially_varying() for f in
                   (self.vector, self.sides, self.roundness) if f is not None)

    def mean(self):
        if self.is_spatially_varying():
            raise RuntimeError('A radial tiling field needs a shading point')
        return self.eval_1(dr.zeros(mi.SurfaceInteraction3f))

    def to_string(self):
        return f'BlenderRadialTiling[channel={self.channel}]'


mi.register_field('blender_radial_tiling', lambda props: BlenderRadialTiling(props))
