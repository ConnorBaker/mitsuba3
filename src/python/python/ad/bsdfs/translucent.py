"""Blender Translucent BSDF, a two-sided Lambertian transmitter."""

from __future__ import annotations

import drjit as dr
import mitsuba as mi


class TranslucentBSDF(mi.BSDF):
    def __init__(self, props):
        super().__init__(props)
        self.color = props.get_texture("color", 1.0)
        self.m_flags = (mi.BSDFFlags.DiffuseTransmission |
                        mi.BSDFFlags.FrontSide | mi.BSDFFlags.BackSide)
        self.m_components = [self.m_flags]

    def eval(self, ctx, si, wo, active=True):
        return self.eval_pdf(ctx, si, wo, active)[0]

    def pdf(self, ctx, si, wo, active=True):
        # A hemisphere test alone cannot distinguish inactive lanes. The
        # mask also matters for position-dependent fields on absent hits.
        valid = ((si.wi.z * wo.z < 0.0) & active &
                 ctx.is_enabled(+mi.BSDFFlags.DiffuseTransmission))
        return dr.select(valid, dr.abs(wo.z) * dr.inv_pi, 0.0)

    def eval_pdf(self, ctx, si, wo, active=True):
        pdf = self.pdf(ctx, si, wo, active)
        valid = pdf > 0.0
        value = dr.select(valid, self.color.eval(si, valid) * pdf,
                          mi.UnpolarizedSpectrum(0.0))
        return (mi.mueller.depolarizer(value) if mi.is_polarized else value), pdf

    def sample(self, ctx, si, sample1, sample2, active=True):
        bs = mi.BSDFSample3f()
        bs.wo = mi.warp.square_to_cosine_hemisphere(sample2)
        bs.wo.z = dr.select(si.wi.z > 0, -bs.wo.z, bs.wo.z)
        bs.pdf = self.pdf(ctx, si, bs.wo, active)
        bs.eta = mi.Float(1.0)
        bs.sampled_component = mi.UInt32(0)
        bs.sampled_type = +mi.BSDFFlags.DiffuseTransmission
        valid = bs.pdf > 0.0
        weight = dr.select(valid, self.color.eval(si, valid), mi.UnpolarizedSpectrum(0.0))
        return bs, (mi.mueller.depolarizer(weight) if mi.is_polarized else weight)

    def traverse(self, cb):
        cb.put('color', self.color, mi.ParamFlags.Differentiable)

    def to_string(self):
        return f'TranslucentBSDF[color={self.color}]'


mi.register_bsdf("translucent", lambda props: TranslucentBSDF(props))
