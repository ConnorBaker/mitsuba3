"""Surface-only outputs of the Cycles Texture Coordinate node."""

import math

import drjit as dr
import mitsuba as mi

from ._base import TextureBase, shading_normal
from .blender_geometry import _rows


class BlenderSurfaceCoordinate(TextureBase):
    """Map the shading point to the frame appropriate to one coordinate output."""

    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized:
            raise ValueError('Blender surface coordinates require a JIT RGB variant.')
        self.channel = props.get('channel', '')
        if self.channel not in ('Normal', 'Reflection', 'Window'):
            raise ValueError(f'Unsupported surface coordinate {self.channel!r}')
        # The XML writer elides identity transforms. For a world-space
        # Reflection coordinate this means the Blender and renderer axes agree.
        if self.channel != 'Reflection' and 'transform' not in props:
            raise ValueError('A surface coordinate requires an explicit frame.')
        self.transform = mi.Transform4f(_rows(props.get('transform', None)))
        self.bump = None
        if self.channel == 'Window':
            self.perspective = props.get('perspective')
            self.scale_x = props.get('scale_x')
            self.scale_y = props.get('scale_y')
            self.center_x = props.get('center_x')
            self.center_y = props.get('center_y')
            if (not all(map(math.isfinite, (self.scale_x, self.scale_y,
                                            self.center_x, self.center_y)))
                    or min(self.scale_x, self.scale_y) <= 0.):
                raise ValueError('Invalid Blender camera projection.')
        elif 'bump_reference' in props:
            self.bump = props.get_texture('bump_reference')

    def traverse(self, cb):
        if self.bump is not None:
            cb.put('bump_reference', self.bump, mi.ParamFlags.Differentiable)

    def eval_3(self, si, active=True):
        if self.channel == 'Window':
            # camera_world_to_ndc uses the full film, including for secondary
            # hits. Cycles sets z to zero. It does not clip outside the frame.
            p = self.transform @ mi.Point3f(si.p)
            w = p.z if self.perspective else mi.Float(1.)
            denom = dr.select(w == 0., 1., w)
            return mi.Color3f((p.x * self.scale_x + self.center_x * w) / denom,
                              (p.y * self.scale_y + self.center_y * w) / denom,
                              0.) * dr.select(w == 0., 0., 1.)

        wi = si.to_world(si.wi)
        n = shading_normal(si, self.bump, active)
        if self.channel == 'Normal':
            # Cycles flips sd->N using the geometric side of the surface
            # before bringing it into object space by inverse transpose.
            n = dr.select(dr.dot(wi, si.n) < 0., -n, n)
            v = mi.Vector3f(self.transform @ mi.Normal3f(n))
            length = dr.norm(v)
            return mi.Color3f(v / dr.select(length > 0., length, 1.))

        # -reflect(sd->wi, sd->N), expressed in Blender world axes.
        reflected = 2. * dr.dot(wi, n) * n - wi
        return mi.Color3f(self.transform @ mi.Vector3f(reflected))

    def eval_color3(self, si, active=True):
        return self.eval_3(si, active)

    def eval_1(self, si, active=True):
        v = self.eval_3(si, active)
        return (v.x + v.y + v.z) * (1. / 3.)

    def mean(self):
        raise RuntimeError('blender_surface_coordinate needs a shading point')

    def is_spatially_varying(self):
        return True

    def to_string(self):
        return f'BlenderSurfaceCoordinate[{self.channel}]'


mi.register_field('blender_surface_coordinate', lambda props: BlenderSurfaceCoordinate(props))
