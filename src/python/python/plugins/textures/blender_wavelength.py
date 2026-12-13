"""Cycles' visible-wavelength shader node, in the selected scene working space."""

import drjit as dr
import mitsuba as mi

from ._base import TextureBase
from .blender_geometry import _rows


def _sample_xyz(nm):
    # Cycles kernel/tables.h uses four decimals at the 5 nm knots. All 81
    # rows are the rounded values from Mitsuba's existing CIE 1931 tables.
    return dr.round(mi.Vector3f(mi.cie1931_xyz(nm)) * 10000.) * .0001


class BlenderWavelength(TextureBase):
    """Match svm_math_wavelength_color_xyz and svm_node_wavelength.

    Unlike spectral path tracing, this material operation produces RGB.
    It does not include a D65 spectral power distribution. Clip only after
    converting the interpolated XYZ value into the film's working space.
    """

    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized:
            raise ValueError('blender_wavelength requires a JIT RGB variant')
        self.nm = props.get_unbounded_texture('nanometers', 500.)
        rows = _rows(props.get('from_xyz'))
        self.from_xyz = mi.Transform4f(rows)
        self.to_xyz = self.from_xyz.inverse()

    def eval_3(self, si, active=True):
        nm = self.nm.eval_1(si, active)
        x = (nm - 380.) * .2
        # float_to_int in Cycles truncates toward zero. The (-1, 0)
        # interval extrapolates the first two knots. The last is exclusive.
        i = mi.Int32(x)
        # Test the original input. CUDA contraction of the affine map
        # can round an exact 375 nm to a position just above -1.
        valid = active & (nm > 375.) & (nm < 780.)
        lo = mi.Float(dr.clip(i, 0, 79)) * 5. + 380.
        xyz = dr.lerp(_sample_xyz(lo), _sample_xyz(lo + 5.), x - mi.Float(i))
        color = mi.Color3f(self.from_xyz @ xyz) * (1. / 2.52)
        return dr.select(valid, dr.maximum(color, 0.), mi.Color3f(0.))

    def eval_color3(self, si, active=True):
        return self.eval_3(si, active)

    def eval_1(self, si, active=True):
        return (self.to_xyz @ mi.Vector3f(self.eval_3(si, active))).y

    def traverse(self, cb):
        cb.put('nanometers', self.nm, mi.ParamFlags.Differentiable)

    def is_spatially_varying(self):
        return self.nm.is_spatially_varying()

    def mean(self):
        if self.is_spatially_varying():
            raise RuntimeError('A wavelength field needs a shading point')
        return self.eval_1(dr.zeros(mi.SurfaceInteraction3f))

    def to_string(self):
        return f'BlenderWavelength[nm={self.nm}]'


mi.register_field('blender_wavelength', lambda props: BlenderWavelength(props))
