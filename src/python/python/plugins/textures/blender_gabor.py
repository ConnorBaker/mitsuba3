# SPDX-FileCopyrightText: 2024 Blender Foundation
# SPDX-License-Identifier: Apache-2.0
"""A Dr.Jit port of Cycles 5.3.1 intern/cycles/kernel/svm/gabor.h.

Preserve the SVM's impulse seeds, orientation, phasor sums and normalization.
The cell loops are symbolic. Pole handling also covers degenerate linked
orientations. See ../../ad/bsdfs/tables/LICENSE-sheen.txt.
"""

import math

import drjit as dr
import mitsuba as mi

from ._base import TextureBase
from .blender_hash import hash_float3_to_float as hash3, hash_float4_to_float as hash4
from .blender_hash import hash_float4_to_float3
from .blender_patterns import _choice


def _angles(v):
    # Avoid evaluating 0/0 at a polar axis. Linked zero vectors use
    # Blender's default orientation in the xy plane.
    length = dr.norm(v)
    axis = dr.select(length > 0., v / dr.select(length > 0., length, 1.),
                     mi.Vector3f(math.sqrt(.5), math.sqrt(.5), 0.))
    radial = dr.sqrt(dr.square(axis.x) + dr.square(axis.y))
    phi = dr.safe_acos(axis.x / dr.select(radial > 0., radial, 1.))
    phi = dr.select(radial > 0., dr.select(axis.y < 0., -phi, phi), 0.)
    return axis, dr.safe_acos(axis.z), phi


def _phasor(q, frequency, isotropy, orientation, dim):
    """Accumulate eight impulses per neighboring cell, x moving fastest."""
    origin = dr.floor(q)
    local = q - origin
    if dim == 3:
        axis, polar, azimuth = _angles(orientation)

    def impulse(i, acc, partial):
        cell = i >> 3
        seed = mi.Float((i & 7) * 3)
        offset = mi.Vector3f(mi.Float(cell % 3) - 1.,
                             mi.Float((cell // 3) % 3) - 1.,
                             mi.Float(cell // 9) - 1. if dim == 3 else 0.)
        x, y, z = origin + offset
        if dim == 2:
            a = orientation + (hash3(x, y, seed) - .5) * math.pi * isotropy
            s, c = dr.sincos(a)
            direction = mi.Vector3f(c, s, 0.)
            center = mi.Vector3f(hash3(x, y, seed + 1.),
                                 hash3(seed + 1., x, y), 0.)
            weight = hash3(x, y, seed + 2.)
        else:
            theta = polar + hash4(x, y, z, seed) * math.pi * isotropy
            phi = azimuth + hash4(z, x, seed, y) * math.pi * isotropy
            st, ct = dr.sincos(theta)
            sp, cp = dr.sincos(phi)
            direction = dr.select(isotropy == 0., axis,
                                  mi.Vector3f(st * cp, st * sp, ct))
            center = mi.Vector3f(hash_float4_to_float3(x, y, z, seed + 1.))
            weight = hash4(x, y, z, seed + 2.)

        delta = local - offset - center
        r2 = dr.squared_norm(delta)
        envelope = dr.exp(-math.pi * r2) * (.5 + .5 * dr.cos(math.pi * r2))
        phase = (2. * math.pi) * dr.dot(delta, frequency * direction)
        sine, cosine = dr.sincos(phase)
        phasor = dr.select(weight < .5, -envelope, envelope) * mi.Vector2f(cosine, sine)
        partial = partial + dr.select(r2 < 1., phasor, mi.Vector2f(0.))
        last = (i & 7) == 7
        return i + 1, dr.select(last, acc + partial, acc), dr.select(last, mi.Vector2f(0.), partial)

    count = 8 * 3 ** dim
    _, total, _ = dr.while_loop(
        state=(mi.UInt32(0), mi.Vector2f(0.), mi.Vector2f(0.)),
        cond=lambda i, *_: i < count, body=impulse, mode='symbolic',
        max_iterations=count, label='Gabor impulses')
    return total


class BlenderGabor(TextureBase):
    """Sparse Gabor convolution for one connected Blender output."""

    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized:
            raise ValueError('Gabor fields require a JIT RGB variant.')
        self.channel = _choice(props, 'channel', ('value', 'phase', 'intensity'))
        self.dim = props.get('dimensions', 2)
        if self.dim not in (2, 3):
            raise ValueError('Gabor requires two or three dimensions.')
        scalars = {'scale': 5., 'frequency': 2., 'anisotropy': 1.}
        if self.dim == 2:
            scalars['orientation'] = math.pi / 4
        self.inputs = {key: props.get_unbounded_texture(key, default)
                       for key, default in scalars.items()}
        for key in ('orientation', 'vector'):
            if key not in scalars and key in props:
                self.inputs[key] = props.get_unbounded_texture(key)

    def eval_1(self, si, active=True):
        def scalar(key):
            return self.inputs[key].eval_1(si, active)

        if 'vector' in self.inputs:
            point = mi.Vector3f(self.inputs['vector'].eval_3(si, active))
        else:
            point = mi.Vector3f(si.uv.x, si.uv.y, 0.)
        if self.dim == 2:
            point.z = 0.
            orientation = scalar('orientation')
        elif 'orientation' in self.inputs:
            orientation = mi.Vector3f(self.inputs['orientation'].eval_3(si, active))
        else:
            orientation = mi.Vector3f(1., 1., 0.)
        p = _phasor(point * scalar('scale'), dr.maximum(.001, scalar('frequency')),
                    1. - dr.clip(scalar('anisotropy'), 0., 1.), orientation, self.dim)
        norm = 6. if self.dim == 2 else 6. * (2. ** -.25)
        if self.channel == 'phase':
            return (dr.atan2(p.y, p.x) + math.pi) / (2. * math.pi)
        if self.channel == 'intensity':
            return dr.norm(p) / norm
        return .5 * (p.y / norm) + .5

    def eval_3(self, si, active=True):
        return mi.Color3f(self.eval_1(si, active))

    def eval_color3(self, si, active=True):
        return self.eval_3(si, active)

    def is_spatially_varying(self):
        return 'vector' not in self.inputs or any(
            field.is_spatially_varying() for field in self.inputs.values())

    def traverse(self, cb):
        for name, field in self.inputs.items():
            cb.put(name, field, mi.ParamFlags.Differentiable | mi.ParamFlags.Discontinuous)

    def mean(self):
        return .5

    def to_string(self):
        return f'BlenderGabor[dimensions={self.dim}, channel={self.channel}]'


mi.register_field('blender_gabor', lambda props: BlenderGabor(props))
