"""Evaluate Blender's cooked Hosek–Wilkie CIE XYZ sky as a directional Field."""

from math import isfinite

import drjit as dr
import mitsuba as mi

from ._base import TextureBase


def _values(props, name, count):
    values = [float(token) for token in props.get(name, '').split()]
    if len(values) != count or not all(map(isfinite, values)):
        raise ValueError(f'blender_hosek_sky expects {count} finite values in {name}.')
    return values


class BlenderHosekSky(TextureBase):
    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized:
            raise ValueError('blender_hosek_sky requires an unpolarized RGB variant.')
        self.vector = props.get_unbounded_texture('vector')
        self.sun_theta, self.sun_phi = _values(props, 'sun_angles', 2)
        values = _values(props, 'xyz_model', 30)
        self.config = tuple(mi.ScalarColor3f(values[i], values[i + 10], values[i + 20]) for i in range(9))
        self.radiance = mi.ScalarColor3f(values[9], values[19], values[29])
        rgb = _values(props, 'xyz_to_rgb', 9)
        self.rgb_rows = tuple(mi.ScalarVector3f(*rgb[i:i + 3]) for i in (0, 3, 6))

    def traverse(self, cb):
        cb.put('vector', self.vector, mi.ParamFlags.Differentiable)

    def _sky(self, vector):
        theta = dr.safe_acos(vector.z)
        phi = .5 * dr.pi - dr.atan2(vector.y, vector.x)
        sin_theta, cos_theta = dr.sincos(theta)
        sin_sun, cos_sun = dr.sincos(mi.Float(self.sun_theta))
        gamma = dr.safe_acos(sin_theta * sin_sun * dr.cos(phi - self.sun_phi) + cos_theta * cos_sun)
        # Compute the sun angle on the original direction, then apply the
        # Blender horizon clamp only to the distribution's zenith term.
        cos_theta = dr.cos(dr.minimum(theta, .5 * dr.pi - .001))
        cos_gamma = dr.cos(gamma)
        a, b, c, d, e, f, g, h, i = self.config
        rayleigh = dr.square(cos_gamma)
        mie = (1. + rayleigh) / (1. + dr.square(i) - 2. * i * cos_gamma)**1.5
        distribution = (1. + a * dr.exp(b / (cos_theta + .01))) * (
            c + d * dr.exp(e * gamma) + f * rayleigh + g * mie + h * dr.sqrt(cos_theta))
        xyz = mi.Vector3f(distribution * self.radiance)
        return dr.maximum(mi.Color3f(*(dr.dot(row, xyz) for row in self.rgb_rows)), 0.) * (2. * dr.pi / 683.)

    def eval_3(self, si, active=True):
        vector = mi.Vector3f(self.vector.eval_3(si, active))
        return self._sky(vector)

    def eval_color3(self, si, active=True):
        return mi.UnpolarizedSpectrum(self.eval_3(si, active))

    def eval_1(self, si, active=True):
        return mi.luminance(self.eval_3(si, active))

    def mean(self):
        return mi.luminance(self._sky(mi.Vector3f(0., 0., 1.)))

    def is_spatially_varying(self):
        return self.vector.is_spatially_varying()

    def to_string(self):
        return 'BlenderHosekSky[]'


mi.register_field('blender_hosek_sky', lambda props: BlenderHosekSky(props))
