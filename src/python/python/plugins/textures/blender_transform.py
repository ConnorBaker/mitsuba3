"""Coordinate transforms for static Blender camera and surface graphs."""

import drjit as dr
import mitsuba as mi

from ._base import TextureBase
from .blender_geometry import _rows


def _unit(vector):
    length = dr.norm(vector)
    return vector / dr.select(length > 0, length, 1.)


class BlenderTransform(TextureBase):
    """Apply a typed affine transform or evaluate camera-space shading position."""

    VECTORS = ('POINT', 'VECTOR', 'NORMAL')
    CAMERA = ('Camera', 'View Vector', 'View Z Depth', 'View Distance')

    def __init__(self, props):
        TextureBase.__init__(self, props)
        self.channel = props.get('channel', '')
        if self.channel not in self.CAMERA + self.VECTORS:
            raise ValueError(f'blender_transform: unknown channel {self.channel!r}')
        if 'transform' not in props:
            raise ValueError('blender_transform requires an explicit transform')
        self.transform = mi.Transform4f(_rows(props.get('transform')))
        if self.channel in self.VECTORS:
            if 'vector' not in props:
                raise ValueError('blender_transform requires a vector input')
            self.vector = props.get_unbounded_texture('vector')
        else:
            if 'vector' in props:
                raise ValueError('blender_transform: camera channels use the shading point')
            self.vector = None

    def traverse(self, cb):
        if self.vector is not None:
            cb.put('vector', self.vector, mi.ParamFlags.Differentiable)

    def _evaluate(self, si, active):
        if self.vector is not None:
            v = self.vector.eval_3(si, active)
            if self.channel == 'NORMAL':
                return _unit(mi.Vector3f(self.transform @ mi.Normal3f(v)))
            if self.channel == 'POINT':
                return mi.Vector3f(self.transform @ mi.Point3f(v))
            return self.transform @ mi.Vector3f(v)
        position = mi.Vector3f(self.transform @ mi.Point3f(si.p))
        if self.channel == 'Camera':
            return position
        if self.channel == 'View Vector':
            return _unit(position)
        if self.channel == 'View Z Depth':
            return mi.Vector3f(position.z)
        return mi.Vector3f(dr.norm(position))

    def eval_3(self, si, active=True):
        return mi.Color3f(self._evaluate(si, active))

    def eval_1(self, si, active=True):
        value = self._evaluate(si, active)
        if self.channel in ('View Z Depth', 'View Distance'):
            return value.x
        return (value.x + value.y + value.z) * (1. / 3.)

    def eval_color3(self, si, active=True):
        return mi.UnpolarizedSpectrum(self.eval_3(si, active))

    def is_spatially_varying(self):
        return self.vector is None or self.vector.is_spatially_varying()

    def mean(self):
        raise RuntimeError('blender_transform needs a shading point')

    def to_string(self):
        return f'BlenderTransform[{self.channel}]'


mi.register_field('blender_transform', lambda props: BlenderTransform(props))
