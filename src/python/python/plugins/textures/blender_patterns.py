# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-License-Identifier: Apache-2.0
"""Dr.Jit ports of Cycles Wave, Brick and Magic (Blender 5.3.1).

Based on intern/cycles/kernel/svm/{wave,brick,magic}.h. Changes include
vectorized branch selection, Field inputs and safe denominators. See
../../ad/bsdfs/tables/LICENSE-sheen.txt for the Apache License 2.0.
"""

import math

import drjit as dr
import mitsuba as mi

from ._base import TextureBase
from .noise_texture import fractal_fbm, MAX_DETAIL


def _choice(props, name, choices):
    value = props.get(name, choices[0])
    if value not in choices:
        raise ValueError(f'Unsupported {name} {value!r}. Expected one of {choices}.')
    return value


class _Pattern(TextureBase):
    """Input factors stay scalar even when the caller requests RGB."""

    scalars = {}
    colors = {}

    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized:
            raise ValueError('Blender procedural patterns require a JIT RGB variant.')
        self.channel = _choice(props, 'channel', ('color', 'fac'))
        self.inputs = {name: props.get_unbounded_texture(name, value)
                       for name, value in self.scalars.items()}
        if self.channel == 'color':
            self.inputs.update({name: props.get_unbounded_texture(name, value)
                                for name, value in self.colors.items()})
        if 'vector' in props:
            self.inputs['vector'] = props.get_unbounded_texture('vector')

    def _point(self, si, active):
        if 'vector' in self.inputs:
            return mi.Vector3f(self.inputs['vector'].eval_3(si, active))
        return mi.Vector3f(si.uv.x, si.uv.y, 0.)

    def eval_1(self, si, active=True):
        value = self.eval_3(si, active)
        return value.x if self.channel == 'fac' else mi.luminance(value)

    def eval_color3(self, si, active=True):
        return self.eval_3(si, active)

    def is_spatially_varying(self):
        return 'vector' not in self.inputs or any(
            field.is_spatially_varying() for field in self.inputs.values())

    def mean(self):
        return .5

    def traverse(self, cb):
        for name, field in self.inputs.items():
            cb.put(name, field, mi.ParamFlags.Differentiable)

    def to_string(self):
        return f'{type(self).__name__}[channel={self.channel}]'


def _wave_phase(p, kind, axis):
    if kind == 'BANDS':
        if axis == 'DIAGONAL':
            return (p.x + p.y + p.z) * 10.
        return p['XYZ'.index(axis)] * 20.
    if axis != 'SPHERICAL':
        i = 'XYZ'.index(axis)
        return dr.safe_sqrt(dr.square(p[(i + 1) % 3]) + dr.square(p[(i + 2) % 3])) * 20.
    return dr.norm(p) * 20.


def _wave_profile(phase, profile):
    if profile == 'SIN':
        return .5 + .5 * dr.sin(phase - math.pi / 2.)
    phase = phase / (2. * math.pi)
    if profile == 'SAW':
        return phase - dr.floor(phase)
    return 2. * dr.abs(phase - dr.floor(phase + .5))


class BlenderWave(_Pattern):
    scalars = {'scale': 5., 'distortion': 0., 'detail': 2.,
               'detail_scale': 1., 'detail_roughness': .5, 'phase_offset': 0.}

    def __init__(self, props):
        super().__init__(props)
        self.kind = _choice(props, 'wave_type', ('BANDS', 'RINGS'))
        self.profile = _choice(props, 'wave_profile', ('SIN', 'SAW', 'TRI'))
        if self.kind == 'BANDS':
            self.axis = _choice(props, 'bands_direction', ('X', 'Y', 'Z', 'DIAGONAL'))
        else:
            self.axis = _choice(props, 'rings_direction', ('X', 'Y', 'Z', 'SPHERICAL'))
        # Avoid compiling sixteen Perlin octaves for an undistorted wave.
        distortion = props.get('distortion', 0.)
        self.distort = not isinstance(distortion, (float, int)) or distortion != 0.
        detail = props.get('detail', 2.)
        if isinstance(detail, (float, int)):
            if self.distort and not 0. <= detail <= MAX_DETAIL:
                raise ValueError(f'Wave detail must be in [0, {MAX_DETAIL}].')
            self.octaves = int(detail) + 1
        else:
            self.octaves = int(MAX_DETAIL) + 1

    def parameters_changed(self, keys):
        if not keys or 'distortion' in keys:
            self.distort = True
        if not keys or 'detail' in keys:
            self.octaves = int(MAX_DETAIL) + 1

    def eval_3(self, si, active=True):
        def scalar(name):
            return self.inputs[name].eval_1(si, active)

        p = self._point(si, active) * scalar('scale')
        # Cycles offsets before applying its frequency to avoid cell seams.
        p = (p + 1e-6) * .999999
        phase = _wave_phase(p, self.kind, self.axis) + scalar('phase_offset')
        if self.distort:
            v = p * scalar('detail_scale')
            detail = dr.clip(scalar('detail'), 0., MAX_DETAIL)
            noise = fractal_fbm([v.x, v.y, v.z], 3, detail,
                                scalar('detail_roughness'), 2., True, self.octaves)
            distortion = scalar('distortion')
            phase += dr.select(distortion != 0., distortion * (2. * noise - 1.), 0.)
        return mi.Color3f(_wave_profile(phase, self.profile))


def _brick_noise(row, column):
    # This is a different integer hash from Cycles' Noise Texture. Cast
    # the signed cell indices before mixing to wrap at 32 bits on CUDA.
    n = (mi.UInt32(row) << 16) + (mi.UInt32(column) & 0xffff)
    n = (n + 1013) & 0x7fffffff
    n = (n >> 13) ^ n
    n = (n * (n * n * 60493 + 19990303) + 1376312589) & 0x7fffffff
    return mi.Float(n) * (1. / 2147483648.)


def _brick(x, y, width, height, size, smooth, offset, offset_frequency,
           squash, squash_frequency):
    row = mi.Int32(dr.floor(y / dr.select(height != 0., height, 1.)))
    if offset_frequency and squash_frequency:
        width *= dr.select(row % squash_frequency == 0, squash, 1.)
        x += dr.select(row % offset_frequency == 0, width * offset, 0.)
    col = mi.Int32(dr.floor(x / dr.select(width != 0., width, 1.)))
    x, y = x - width * mi.Float(col), y - height * mi.Float(row)
    d = dr.minimum(dr.minimum(x, y), dr.minimum(width - x, height - y))
    t = 1. - d / dr.select(size != 0., size, 1.)
    t = dr.clip(t / dr.select(smooth != 0., smooth, 1.), 0., 1.)
    soft = dr.square(t) * (3. - 2. * t)
    fac = dr.select(d >= size, 0., dr.select(smooth == 0., 1., soft))
    # Zero dimensions are outside the Brick sockets' range. Collapse
    # degenerate cells in a linked map to the mortar instead of a NaN.
    return row, col, dr.select((width == 0.) | (height == 0.), 1., fac)


class BlenderBrick(_Pattern):
    scalars = {'scale': 5., 'mortar_size': .02, 'mortar_smooth': .1,
               'brick_width': .5, 'row_height': .25}
    colors = {'bias': 0., 'color1': .8, 'color2': .2, 'mortar': 0.}

    def __init__(self, props):
        super().__init__(props)
        self.offset = props.get('offset', .5)
        self.squash = props.get('squash', 1.)
        self.offset_frequency = props.get('offset_frequency', 2)
        self.squash_frequency = props.get('squash_frequency', 2)
        for name in ('brick_width', 'row_height'):
            raw = props.get(name, self.scalars[name])
            if isinstance(raw, (int, float)) and raw <= 0.:
                raise ValueError(f'Brick {name} must be positive.')

    def eval_3(self, si, active=True):
        def scalar(name):
            return self.inputs[name].eval_1(si, active)

        p = self._point(si, active) * scalar('scale')
        row, col, fac = _brick(p.x, p.y, scalar('brick_width'), scalar('row_height'),
                               scalar('mortar_size'), scalar('mortar_smooth'),
                               self.offset, self.offset_frequency, self.squash,
                               self.squash_frequency)
        if self.channel == 'fac':
            return mi.Color3f(fac)
        t = dr.clip(_brick_noise(row, col) + scalar('bias'), 0., 1.)
        a = self.inputs['color1'].eval_3(si, active)
        b = self.inputs['color2'].eval_3(si, active)
        mortar = self.inputs['mortar'].eval_3(si, active)
        return mi.Color3f(dr.lerp(dr.lerp(a, b, t), mortar, fac))


def _magic(px, py, pz, d, depth):
    period = 2. * math.pi

    def wrap(x):
        return dr.fma(-dr.trunc(x / period), period, x)

    px, py, pz = wrap(px), wrap(py), wrap(pz)
    x = dr.sin((px + py + pz) * 5.)
    y = dr.cos((-px + py - pz) * 5.)
    z = -dr.cos((-px - py + pz) * 5.)
    if depth > 0:
        x, y, z = x * d, y * d, z * d
        y = -dr.cos(x - y + z) * d
    if depth > 1:
        x = dr.cos(x - y - z) * d
    if depth > 2:
        z = dr.sin(-x - y - z) * d
    if depth > 3:
        x = -dr.cos(-x + y - z) * d
    if depth > 4:
        y = -dr.sin(-x + y + z) * d
    if depth > 5:
        y = -dr.cos(-x + y + z) * d
    if depth > 6:
        x = dr.cos(x + y + z) * d
    if depth > 7:
        z = dr.sin(x + y - z) * d
    if depth > 8:
        x = -dr.cos(-x - y + z) * d
    if depth > 9:
        y = -dr.sin(x - y + z) * d
    denominator = dr.select(d != 0., 2. * d, 1.)
    return .5 - x / denominator, .5 - y / denominator, .5 - z / denominator


class BlenderMagic(_Pattern):
    scalars = {'scale': 5., 'distortion': 1.}

    def __init__(self, props):
        super().__init__(props)
        self.depth = props.get('turbulence_depth', 2)
        if not isinstance(self.depth, int) or not 0 <= self.depth <= 10:
            raise ValueError('Magic turbulence_depth must be an integer in [0, 10].')

    def eval_3(self, si, active=True):
        p = self._point(si, active) * self.inputs['scale'].eval_1(si, active)
        d = self.inputs['distortion'].eval_1(si, active)
        x, y, z = _magic(p.x, p.y, p.z, d, self.depth)
        if self.channel == 'fac':
            return mi.Color3f((x + y + z) / 3.)
        return mi.Color3f(x, y, z)


mi.register_field('blender_wave', lambda props: BlenderWave(props))
mi.register_field('blender_brick', lambda props: BlenderBrick(props))
mi.register_field('blender_magic', lambda props: BlenderMagic(props))
