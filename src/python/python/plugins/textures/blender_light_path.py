"""Blender Light Path visibility outputs on path and volpath interactions.

The integrators tag the last real scattering event. Transmission can coincide
with diffuse or glossy, and a transparent crossing preserves the prior event.
An untagged interaction or an explicit all-shapes query has no event. Depth,
distance and singular-vs-glossy queries require additional path state.
"""

import drjit as dr
import mitsuba as mi

from ._base import TextureBase


_EVENTS = {
    'Is Camera Ray': int(mi.RayMask.Camera),
    'Is Shadow Ray': int(mi.RayMask.Shadow),
    'Is Diffuse Ray': int(mi.RayMask.Diffuse),
    'Is Glossy Ray': int(mi.RayMask.Glossy),
    'Is Transmission Ray': int(mi.RayMask.Transmission),
    'Is Volume Scatter Ray': int(mi.RayMask.VolumeScatter),
}
_ALL_EVENTS = sum(_EVENTS.values())


class LightPath(TextureBase):
    def __init__(self, props):
        super().__init__(props)
        self.channel = str(props.get('channel', ''))
        if self.channel not in _EVENTS:
            raise ValueError(f'blender_light_path: unsupported channel {self.channel!r}')
        self.bit = _EVENTS[self.channel]

    def eval_1(self, si, active=True):
        tags = si.ray_mask & _ALL_EVENTS
        valid = active & (tags != _ALL_EVENTS)
        return dr.select(valid & ((tags & self.bit) != 0), 1.0, 0.0)

    def eval_3(self, si, active=True):
        return mi.Color3f(self.eval_1(si, active))

    def eval_color3(self, si, active=True):
        return self.eval_3(si, active)

    def mean(self):
        return mi.Float(.5)

    def is_spatially_varying(self):
        return True

    def to_string(self):
        return f'LightPath[channel={self.channel!r}]'


mi.register_field('blender_light_path', LightPath)
