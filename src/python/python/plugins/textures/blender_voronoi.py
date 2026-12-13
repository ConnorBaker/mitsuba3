# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2013 Inigo Quilez
# SPDX-License-Identifier: Apache-2.0 AND MIT
"""Cycles 5.3.1 Voronoi in Dr.Jit, with symbolic cell and octave loops.

Based on intern/cycles/{kernel/svm/voronoi.h,util/hash.h}. The signed
PCG hash, neighborhoods and search order are part of the shader. See
LICENSE-voronoi.txt and ../../ad/bsdfs/tables/LICENSE-sheen.txt.
"""

import drjit as dr
import mitsuba as mi

from ._base import TextureBase
from .blender_hash import hash_float_to_float, hash_float_to_float3
from .blender_patterns import _choice


def _pcg(cell, dim):
    """Signed PCG used by Cycles in two or more dimensions.

    A component uses the already updated components preceding it. Keep
    the arithmetic right shift and the final 31-bit mask in that order.
    """
    words = [mi.Int32(cell[j]) * 1664525 + 1013904223 for j in range(dim)]
    for step in range(2):
        if dim == 2:
            words[0] += words[1] * 1664525
            words[1] += words[0] * 1664525
        else:
            words[0] += words[1] * words[-1]
            words[1] += words[2] * words[0]
            words[2] += words[0] * words[1]
            if dim == 4:
                words[3] += words[1] * words[2]
        if step == 0:
            words = [v ^ (v >> 16) for v in words]
    return [mi.Float(v & 0x7fffffff) * (2. ** -31) for v in words]


def _jitter(key, dim):
    if dim == 1:
        return mi.Vector4f(hash_float_to_float(key.x), 0., 0., 0.)
    return mi.Vector4f(*(_pcg(key, dim) + [0.] * (4 - dim)))


def _color(key, dim):
    if dim == 1:
        return hash_float_to_float3(key.x)
    # In 2D the point uses PCG2D but the color uses PCG3D with z = 0.
    return mi.Color3f(*_pcg(key, max(dim, 3))[:3])


def _offset(index, radius, dim):
    steps = []
    side = 2 * radius + 1
    for _ in range(dim):
        steps.append(mi.Float(index % side) - radius)
        index = index // side
    return mi.Vector4f(*(steps + [0.] * (4 - dim)))


def _metric(v, dim, kind, exponent, bound=False):
    if dim == 1:
        return dr.abs(v.x)
    if kind == 'MANHATTAN':
        return dr.sum(dr.abs(v))
    if kind == 'CHEBYCHEV':
        return dr.max(dr.abs(v))
    if kind == 'MINKOWSKI':
        d = dr.sum(dr.abs(v) ** exponent)
        return d if bound else d ** dr.rcp(exponent)
    return dr.squared_norm(v) if bound else dr.norm(v)


def _nearest(cell, local, dim, metric, exponent, jitter, second):
    """Keep the first point in a tie. The x offset varies fastest."""
    def visit(i, best, runner_up, first, other):
        offset = _offset(i, 1, dim)
        delta = offset + _jitter(cell + offset, dim) * jitter - local
        dist = _metric(delta, dim, metric, exponent, bound=not second)
        hit = dist < best
        if second:
            other = dr.select(hit, first, dr.select(dist < runner_up, offset, other))
            runner_up = dr.select(hit, best, dr.minimum(dist, runner_up))
        return i + 1, dr.minimum(best, dist), runner_up, dr.select(hit, offset, first), other

    n = 3 ** dim
    _, _, _, first, other = dr.while_loop(
        state=(mi.UInt32(0), mi.Float(dr.inf), mi.Float(dr.inf), mi.Vector4f(0.), mi.Vector4f(0.)),
        cond=lambda i, *_: i < n, body=visit, mode='symbolic', max_iterations=n,
        label='Voronoi nearest points')
    offset = other if second else first
    return offset, offset + _jitter(cell + offset, dim) * jitter


def _smooth(cell, local, dim, metric, exponent, jitter, smoothness, color):
    """Use Cycles' sequential soft minimum, including its color correction."""
    def visit(i, value, rgb, position):
        offset = _offset(i, 2, dim)
        key = cell + offset
        point = offset + _jitter(key, dim) * jitter
        distance = _metric(point - local, dim, metric, exponent)
        s = dr.select(smoothness > 0., smoothness, 1.)
        x = dr.clip(.5 + .5 * (value - distance) / s, 0., 1.)
        w = dr.select(i == 0, 1., x * x * (3. - 2. * x))
        # A linked smoothness may be zero on just some lanes. Those
        # lanes use the smaller F1 neighborhood and its strict tie break.
        hard = (dr.max(dr.abs(offset)) <= 1.) & (distance < value)
        w = dr.select(smoothness > 0., w, mi.Float(hard))
        correction = smoothness * w * (1. - w)
        value = dr.lerp(value, distance, w) - correction
        correction = correction / (1. + 3. * smoothness)
        if color:
            rgb = dr.lerp(rgb, _color(key, dim), w) - correction
        position = dr.lerp(position, point, w) - correction
        return i + 1, value, rgb, position

    n = 5 ** dim
    _, distance, rgb, point = dr.while_loop(
        state=(mi.UInt32(0), mi.Float(1.e10), mi.Color3f(0.), mi.Vector4f(0.)),
        cond=lambda i, *_: i < n, body=visit, mode='symbolic', max_iterations=n,
        label='Voronoi smooth minimum')
    return distance, rgb, cell + point


def _boundary(cell, local, dim, jitter, radius):
    if dim == 1 and not radius:
        left, center, right = (j + jitter * hash_float_to_float(cell.x + j) for j in (-1, 0, 1))
        return dr.minimum(dr.abs(.5 * (left + center) - local.x),
                          dr.abs(.5 * (right + center) - local.x))

    key, closest = _nearest(cell, local, dim, 'EUCLIDEAN', 1., jitter, False)

    def visit(i, best):
        step = _offset(i, 1, dim)
        offset = key + step if radius else step
        point = offset + _jitter(cell + offset, dim) * jitter
        if radius:
            d2 = dr.squared_norm(point - closest)
            candidate = dr.select(i != n // 2, d2, dr.inf)
        else:
            a, b = closest - local, point - local
            delta = b - a
            d2 = dr.squared_norm(delta)
            dist = dr.dot(.5 * (a + b), delta) * dr.rsqrt(dr.maximum(d2, 1.e-4))
            candidate = dr.select(d2 > 1.e-4, dist, dr.inf)
        return i + 1, dr.minimum(best, candidate)

    n = 3 ** dim
    _, best = dr.while_loop(state=(mi.UInt32(0), mi.Float(dr.inf)),
                            cond=lambda i, _: i < n, body=visit, mode='symbolic',
                            max_iterations=n, label='Voronoi boundaries')
    return .5 * dr.sqrt(best) if radius else best


class BlenderVoronoi(TextureBase):
    """A single connected output of a Blender Voronoi texture."""

    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized:
            raise ValueError('Voronoi fields require a JIT RGB variant.')
        self.dim = props.get('dimensions', 3)
        if self.dim not in (1, 2, 3, 4):
            raise ValueError('Voronoi requires one to four dimensions.')
        self.feature = _choice(props, 'feature', ('F1', 'F2', 'SMOOTH_F1',
                                                  'DISTANCE_TO_EDGE', 'N_SPHERE_RADIUS'))
        self.metric = _choice(props, 'metric', ('EUCLIDEAN', 'MANHATTAN', 'CHEBYCHEV', 'MINKOWSKI'))
        self.normalize = props.get('normalize', False)
        if self.feature == 'N_SPHERE_RADIUS':
            channels = ['radius']
        elif self.feature == 'DISTANCE_TO_EDGE':
            channels = ['distance']
        else:
            channels = ['distance', 'color']
            if self.dim > 1:
                channels.append('position')
            if self.dim in (1, 4):
                channels.append('w')
        self.channel = _choice(props, 'channel', tuple(channels))
        inputs = {'scale': 5., 'w': 0., 'detail': 0., 'roughness': .5, 'lacunarity': 2.,
                  'smoothness': 1., 'exponent': .5, 'randomness': 1.}
        detail = props.get('detail', 0.)
        rough = props.get('roughness', .5)
        self.single = ((isinstance(detail, (int, float)) and detail <= 0.) or
                       (isinstance(rough, (int, float)) and rough == 0.))
        if self.channel in ('position', 'w') or self.feature == 'DISTANCE_TO_EDGE':
            lacunarity = props.get('lacunarity', 2.)
            if not self.single and isinstance(lacunarity, (int, float)) and lacunarity == 0.:
                raise ValueError('Fractal Voronoi position and edge outputs need nonzero lacunarity.')
        if self.metric == 'MINKOWSKI' and self.dim > 1:
            e = props.get('exponent', .5)
            if isinstance(e, (int, float)) and e <= 0.:
                raise ValueError('Minkowski distance requires a positive exponent.')
        self.inputs = {k: props.get_unbounded_texture(k, v) for k, v in inputs.items()}
        if 'vector' in props:
            self.inputs['vector'] = props.get_unbounded_texture('vector')

    def eval_3(self, si, active=True):
        def scalar(key):
            return self.inputs[key].eval_1(si, active)

        dim, feature = self.dim, self.feature
        edge = feature == 'DISTANCE_TO_EDGE'
        xyz = mi.Vector3f(0.)
        if dim > 1:
            if 'vector' in self.inputs:
                xyz = mi.Vector3f(self.inputs['vector'].eval_3(si, active))
            else:
                xyz = mi.Vector3f(si.uv.x, si.uv.y, 0.)
        w = scalar('w')
        scale = scalar('scale')
        coords = mi.Vector4f(w if dim == 1 else xyz.x, xyz.y, xyz.z if dim >= 3 else 0.,
                             w if dim == 4 else 0.) * scale
        jitter = dr.clip(scalar('randomness'), 0., 1.)
        if feature == 'N_SPHERE_RADIUS':
            cell = dr.floor(coords)
            return mi.Color3f(_boundary(cell, coords - cell, dim, jitter, True))

        exponent = scalar('exponent')
        smoothness = .5 * dr.clip(scalar('smoothness'), 0., 1.)
        detail = dr.clip(scalar('detail'), 0., 15.)
        roughness = dr.clip(scalar('roughness'), 0., 1.)
        lacunarity = scalar('lacunarity')
        metric = self.metric

        def octave(p):
            cell = dr.floor(p)
            local = p - cell
            if edge:
                return _boundary(cell, local, dim, jitter, False), mi.Color3f(0.), mi.Vector4f(0.)
            if feature == 'SMOOTH_F1':
                return _smooth(cell, local, dim, metric, exponent, jitter, smoothness,
                               self.channel == 'color')
            off, closest = _nearest(cell, local, dim, metric, exponent, jitter, feature == 'F2')
            return (_metric(closest - local, dim, metric, exponent),
                    _color(cell + off, dim) if self.channel == 'color' else mi.Color3f(0.),
                    cell + closest)

        limit = .5 + .5 * jitter
        if not edge:
            bound = mi.Vector4f(*([limit] * dim + [0.] * (4 - dim)))
            limit = _metric(bound, dim, metric, exponent) * (2. if feature == 'F2' else 1.)
        if self.single:
            distance, color, position = octave(coords)
            norm = limit if edge else 1.
        else:
            def accumulate(i, freq, amp, distance, color, position, norm):
                d, rgb, point = octave(coords * freq)
                f = dr.select(freq != 0., freq, 1.)
                t = amp * dr.clip(detail - mi.Float(i) + 1., 0., 1.)
                # Linked frequencies may hit zero within a single primitive.
                # Omit undefined scaled coordinates only on those lanes.
                spatial_weight = dr.select(freq != 0., t, 0.)
                if edge:
                    distance = dr.lerp(distance, dr.minimum(distance, d / f), spatial_weight)
                    norm = dr.lerp(norm, limit / f, spatial_weight)
                else:
                    norm = norm + t
                    distance = distance + d * t
                    color = color + rgb * t
                    position = dr.lerp(position, point / f, spatial_weight)
                return i + 1, freq * lacunarity, amp * roughness, distance, color, position, norm

            end = mi.UInt32(dr.ceil(dr.select(roughness > 0., detail, 0.)))
            _, _, _, distance, color, position, norm = dr.while_loop(
                state=(mi.UInt32(0), mi.Float(1.), mi.Float(1.), mi.Float(8. if edge else 0.),
                       mi.Color3f(0.), mi.Vector4f(0.), limit if edge else mi.Float(0.)),
                cond=lambda i, *_: i <= end, body=accumulate, mode='symbolic',
                max_iterations=16, label='Fractal Voronoi')
        if self.channel == 'color':
            return color / norm if self.normalize else color
        if self.channel == 'distance':
            if self.normalize:
                distance = distance / (norm if edge else norm * limit)
            return mi.Color3f(distance)

        position = dr.select(scale != 0., position / scale, 0.)
        if self.channel == 'w':
            return mi.Color3f(position.x if dim == 1 else position.w)
        return mi.Color3f(position.x, position.y, position.z if dim >= 3 else 0.)

    def eval_color3(self, si, active=True):
        return self.eval_3(si, active)

    def eval_1(self, si, active=True):
        rgb = self.eval_3(si, active)
        return mi.luminance(rgb) if self.channel in ('color', 'position') else rgb.x

    def is_spatially_varying(self):
        return ((self.dim > 1 and 'vector' not in self.inputs) or
                any(x.is_spatially_varying() for x in self.inputs.values()))

    def mean(self):
        return .5

    def traverse(self, cb):
        for name, item in self.inputs.items():
            cb.put(name, item, mi.ParamFlags.Differentiable | mi.ParamFlags.Discontinuous)

    def to_string(self):
        return f'BlenderVoronoi[feature={self.feature}, dimensions={self.dim}, channel={self.channel}]'


mi.register_field('blender_voronoi', lambda props: BlenderVoronoi(props))
