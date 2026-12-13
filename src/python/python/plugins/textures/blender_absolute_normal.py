"""Blender object and world Normal Map inputs in the renderer's hit frame."""

import drjit as dr
import mitsuba as mi

from ._base import TextureBase
from .blender_geometry import _rows


def _unit(v):
    length = dr.norm(v)
    return v / dr.select(length > 0., length, 1.)


class BlenderAbsoluteNormal(TextureBase):
    """Transform an absolute direction before blending with the surface normal.

    Cycles applies DirectX to green first, then the two legacy sign flips.
    Object space normals use the inverse transpose of the instance transform.
    Both inputs to the strength blend have the same geometric-side sign, so
    it can be applied after interpolation. Only the paired Principled frame
    mirrors local z. A regular normalmap adapter needs the outward direction.
    """

    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized:
            raise ValueError('Blender absolute normal maps require a JIT RGB variant.')
        self.color = props.get_unbounded_texture('color')
        self.strength = props.get_unbounded_texture('strength', 1.)
        self.bump = props.get_texture('bump_reference') if 'bump_reference' in props else None
        self.transform = mi.Transform4f(_rows(props.get('to_world', None)))
        self.mirrored = props.get('paired_frame', False)
        self.directx = props.get('directx', False)
        self.legacy = props.get('legacy', False)

    def eval_3(self, si, active=True):
        direction = mi.Vector3f(self.color.eval_3(si, active)) * 2. - 1.
        if self.directx != self.legacy:
            direction.y = -direction.y
        if self.legacy:
            direction.z = -direction.z
        n = _unit(mi.Vector3f(self.transform @ mi.Normal3f(direction)))
        mapped = si.to_local(n)
        base = mi.Vector3f(0., 0., 1.)
        if self.bump is not None:
            base = _unit(mi.Vector3f(self.bump.eval_3(si, active)) * 2. - 1.)
        amount = dr.maximum(self.strength.eval_1(si, active), 0.)
        # In contrast to a tangent map this blend extrapolates above one.
        result = _unit(dr.select(amount == 1., mapped, base + (mapped - base) * amount))
        valid = dr.all(dr.isfinite(result)) & (dr.squared_norm(result) > 0.)
        result = dr.select(valid, result, base)
        if self.mirrored:
            back = dr.dot(si.n, si.to_world(si.wi)) < 0.
            result = dr.select(back, -result, result)
            result.z = dr.select(si.wi.z < 0., -result.z, result.z)
        return mi.Color3f(result * .5 + .5)

    def eval_color3(self, si, active=True):
        return self.eval_3(si, active)

    def eval_1(self, si, active=True):
        raise ValueError('An absolute normal map is a direction field.')

    def traverse(self, cb):
        cb.put('color', self.color, mi.ParamFlags.Differentiable)
        cb.put('strength', self.strength, mi.ParamFlags.Differentiable)
        if self.bump is not None:
            cb.put('bump_reference', self.bump, mi.ParamFlags.Differentiable)

    def mean(self):
        return mi.Float(.5)

    def is_spatially_varying(self):
        return True

    def to_string(self):
        return f'BlenderAbsoluteNormal[paired_frame={self.mirrored}, directx={self.directx}]'


mi.register_field('blender_absolute_normal', lambda props: BlenderAbsoluteNormal(props))
