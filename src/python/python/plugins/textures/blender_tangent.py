"""Blender tangent maps in the paired Principled shader's incident frame."""

import drjit as dr
import mitsuba as mi
from ._base import TextureBase


class BlenderTangent(TextureBase):
    """Convert an encoded tangent Normal Map before combining it with bumps.

    Cycles' svm_node_normal_map flips the whole mapped direction on a
    backfacing triangle. The paired BSDF instead reflects local directions
    across z before evaluating its lobes. Apply both changes of orientation
    here, where the original viewing direction is still available. A height
    gradient, an absolute direction and a raw tangent map have different
    backface behavior, so the BSDF cannot apply this to all normal inputs.
    """

    def __init__(self, props):
        super().__init__(props)
        self.normal = props.get_unbounded_texture('normal')

    def traverse(self, cb):
        cb.put('normal', self.normal, mi.ParamFlags.Differentiable)

    def eval_3(self, si, active=True):
        normal = mi.Color3f(self.normal.eval_3(si, active))
        # Complementing a [0, 1] channel negates its decoded component.
        # Use Ng for Cycles' geometric side, then mirror z according to the
        # shading frame. The tests can disagree for interpolated normals.
        back = dr.dot(si.n, si.to_world(si.wi)) < 0.
        mirrored = si.wi.z < 0.
        return mi.Color3f(dr.select(back, 1. - normal.x, normal.x),
                          dr.select(back, 1. - normal.y, normal.y),
                          dr.select(back ^ mirrored, 1. - normal.z, normal.z))

    def eval_color3(self, si, active=True):
        return mi.UnpolarizedSpectrum(self.eval_3(si, active))

    def eval_1(self, si, active=True):
        raise ValueError('blender_tangent supplies an encoded normal, not a scalar')

    def mean(self):
        return mi.Float(.5)

    def is_spatially_varying(self):
        return True

    def to_string(self):
        return f'BlenderTangent[normal={self.normal}]'


mi.register_field('blender_tangent', lambda props: BlenderTangent(props))
