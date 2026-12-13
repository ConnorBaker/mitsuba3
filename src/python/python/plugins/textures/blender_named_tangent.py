"""Evaluate a Blender tangent-space map in an explicitly selected UV chart."""

import drjit as dr
import mitsuba as mi

from ._base import TextureBase
from .blender_geometry import _rows


def _unit(v):
    length = dr.norm(v)
    return v / dr.select(length > 0., length, 1.)


class BlenderNamedTangent(TextureBase):
    """Return the mapped normal in the hit frame before any backface adapter."""

    def __init__(self, props):
        super().__init__(props)
        self.normal = props.get_unbounded_texture('normal')
        self.transform = mi.Transform4f(_rows(props.get('to_world', None)))
        self.tangent = props.get('tangent_attribute', '')
        self.base = props.get('normal_attribute', '')
        if not self.tangent or not self.base:
            raise ValueError('blender_named_tangent needs a tangent attribute and local normals')

    def eval_3(self, si, active=True):
        # Cycles svm_node_normal_map uses the interpolated tangent directly.
        # Normalizing it or rotating a world-space basis first changes the
        # map on smooth triangles and under nonuniform object scales.
        t = mi.Vector3f(si.shape.eval_attribute_3(self.tangent, si, active))
        sign = si.shape.eval_attribute_1(self.tangent + '_sign', si, active)
        n = _unit(mi.Vector3f(si.shape.eval_attribute_3(self.base, si, active)))
        color = mi.Vector3f(self.normal.eval_3(si, active)) * 2. - 1.
        b = sign * dr.cross(n, t)
        direction = color.x * t + color.y * b + color.z * n
        world = _unit(mi.Vector3f(self.transform @ mi.Normal3f(direction)))
        valid = (sign != 0.) & (dr.squared_norm(world) > 0.) & dr.all(dr.isfinite(world))
        mapped = dr.select(valid, si.to_local(world), mi.Vector3f(0., 0., 1.))
        return mi.Color3f(.5 * mapped + .5)

    def eval_color3(self, si, active=True):
        return self.eval_3(si, active)

    def eval_1(self, si, active=True):
        raise ValueError('A tangent-space normal is a direction field.')

    def traverse(self, cb):
        cb.put('normal', self.normal, mi.ParamFlags.Differentiable)

    def mean(self):
        return mi.Float(.5)

    def is_spatially_varying(self):
        return True

    def to_string(self):
        return f'BlenderNamedTangent[attribute={self.tangent}, normal={self.normal}]'


mi.register_field('blender_named_tangent', lambda props: BlenderNamedTangent(props))
