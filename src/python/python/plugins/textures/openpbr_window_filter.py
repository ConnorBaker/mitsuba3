"""Absorption on every pass through a smooth OpenPBR thin window.

Mitsuba's thindielectric already samples clear-pane reflection and null
transmission. These factors convert its two lobe weights to the respective
absorbing geometric series in the OpenPBR thin-walled case.
"""

import math

import drjit as dr
import mitsuba as mi

from ._base import TextureBase


class WindowFilter(TextureBase):
    def __init__(self, props):
        super().__init__(props)
        if mi.is_polarized or not (mi.is_rgb or mi.is_spectral):
            raise ValueError('OpenPBR thin windows require unpolarized RGB or spectral transport.')
        self.ior = props.get('ior')
        if not math.isfinite(self.ior) or self.ior <= 0.:
            raise ValueError('Expected a positive window IOR.')
        self.absorption = props.get_texture('normal_transmittance')
        self.reflectance = (props.get_texture('specular_color')
                            if 'specular_color' in props else None)

    def traverse(self, cb):
        cb.put('normal_transmittance', self.absorption, mi.ParamFlags.Differentiable)
        if self.reflectance is not None:
            cb.put('specular_color', self.reflectance, mi.ParamFlags.Differentiable)

    def out_type(self):
        return mi.FieldValueType.Spectrum if mi.is_spectral else mi.FieldValueType.Color3

    def out_dim(self):
        return dr.size_v(mi.UnpolarizedSpectrum) if mi.is_spectral else 3

    def _weight(self, si, active, spectral):
        mu, eta = dr.abs(si.wi.z), mi.Float(self.ior)
        f, ct, _, _ = mi.fresnel(mu, eta)
        def sample(field):
            return field.eval(si, active) if spectral else field.eval_3(si, active)

        color = dr.clip(sample(self.absorption), 0., 1.)
        # One crossing has length d/cos(theta_t) by Snell's law.
        # For equal indices, 1 - (1 - mu^2) loses small cosines in
        # float32. Keep the exact straight-through angle and the limit at
        # grazing, where a channel without absorption still transmits.
        cosine = dr.select(eta == 1., mu, -ct)
        a = dr.select(cosine > 0., dr.power(color, dr.rcp(dr.maximum(cosine, 1.e-8))),
                      dr.select(color == 1., 1., 0.))
        denominator = 1. - dr.square(f * a)
        # T = a(1-f)^2 / (1-(af)^2). Divide by the native clear-pane
        # T0 = (1-f)/(1+f), cancelling the grazing zero analytically.
        transmission = a * (1. - dr.square(f)) / dr.select(denominator > 0., denominator, 1.)
        if self.reflectance is None:
            return dr.select(active, transmission, 0.)
        # R = f + afT. Dividing by R0 = 2f/(1+f) also cancels f=0.
        reflection = .5 * ((1. + f) + (1. - f) * a * transmission)
        tint = dr.clip(sample(self.reflectance), 0., 1.)
        return dr.select(active, reflection * tint, 0.)

    def eval_spec(self, si, active=True):
        return self._weight(si, active, True)

    def eval_color3(self, si, active=True):
        return self._weight(si, active, False)

    def eval_3(self, si, active=True):
        return mi.Color3f(self.eval_color3(si, active))

    def eval_1(self, si, active=True):
        return mi.luminance(self.eval_3(si, active))

    def is_spatially_varying(self):
        return (self.absorption.is_spatially_varying() or
                self.reflectance is not None and self.reflectance.is_spatially_varying())

    def to_string(self):
        return f'WindowFilter[ior={self.ior}, reflection={self.reflectance is not None}]'


mi.register_field('openpbr_window_filter', WindowFilter)
