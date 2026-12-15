# SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-License-Identifier: BSD-3-Clause
"""Thin-wall transmission from Blender 5.3.1's Principled BSDF.

Cycles treats the slab as a pair of reflecting interfaces. Its closed-form
Fresnel and absorption sum weights ordinary and mirrored GGX lobes. See
tables/NOTICE-cycles-ggx.txt for the Blender source and license.
"""

import drjit as dr
import mitsuba as mi

from . import cycles_ggx
from .blender_reflection import BlenderReflection
from .common import spectral_color
from .lobes import eta_to_r0


def slab_fresnel(mu, eta, color, tint):
    """Sum the front and back interface series with oblique absorption."""
    real, cos_t, _, _ = mi.fresnel(mu, eta)
    f0 = eta_to_r0(eta)
    s = dr.clip((real - f0) / dr.maximum(1. - f0, 1e-8), 0., 1.)
    front = dr.lerp(f0 * tint, mi.Spectrum(1.), s)
    absorption = dr.select(cos_t < 0.,
        dr.power(color, dr.rcp(dr.maximum(-cos_t, 1e-8))), mi.Spectrum(0.))
    internal = absorption * front
    denom = 1. - dr.square(internal)
    transmission = dr.select(denom > 0.,
        absorption * dr.square(1. - front) / dr.select(denom > 0., denom, 1.), 0.)
    return front + transmission * internal, transmission


def transmission_alpha(alpha, eta):
    """Cycles' double-refraction width, from Kulla and Conty."""
    return dr.clip(alpha * 3.4 * (eta - 1.) * dr.square(eta - .5) /
                   (eta * dr.square(eta)), 0., 1.)


class BlenderThinGlass(mi.BSDF):
    def __init__(self, props):
        super().__init__(props)
        if mi.is_polarized or not (mi.is_rgb or mi.is_spectral):
            raise ValueError('blender_thin_glass requires unpolarized RGB or spectral transport.')
        self.color = props.get_unbounded_texture('color', 1.)
        self.spec_tint = props.get_unbounded_texture('spec_tint', 1.)
        self.roughness = props.get_unbounded_texture('roughness', .5)
        self.ior = props.get_unbounded_texture('ior', 1.5)
        flags = mi.BSDFFlags
        self.m_flags = (flags.FrontSide | flags.BackSide | flags.DeltaReflection |
                        flags.DeltaTransmission | flags.GlossyReflection |
                        flags.GlossyTransmission | flags.Null)
        self.m_components = [self.m_flags]
        self._ggx_tables = cycles_ggx.prepare()

    def traverse(self, cb):
        f = mi.ParamFlags
        cb.put('color', self.color, f.Differentiable)
        cb.put('spec_tint', self.spec_tint, f.Differentiable)
        cb.put('roughness', self.roughness, f.Differentiable | f.Discontinuous)
        cb.put('ior', self.ior, f.Differentiable | f.Discontinuous)

    def _slab(self, si, active):
        eta = dr.maximum(self.ior.eval_1(si, active), 1e-5)
        color = dr.clip(spectral_color(self.color, si, active), 0., 1.)
        tint = dr.maximum(spectral_color(self.spec_tint, si, active), 0.)
        alpha = dr.square(dr.clip(self.roughness.eval_1(si, active), 0., 1.))
        r, t = slab_fresnel(dr.abs(si.wi.z), eta, color, tint)
        return r, t, tint, alpha, transmission_alpha(alpha, eta)

    def _events(self, ctx, si, active):
        flags = mi.BSDFFlags
        r, t, tint, ar, at = self._slab(si, active)
        mu = dr.abs(si.wi.z)
        # Both lobes are compensated, even with distribution=GGX on the
        # opaque portion of the Principled node. Lookup precedes blur.
        r *= cycles_ggx.reflection(dr.sqrt(ar), mu, tint)[0]
        t *= cycles_ggx.reflection(dr.sqrt(at), mu, mi.Spectrum(1.))[0]
        # A smooth non-camera crossing is transparent in Cycles. Unknown
        # events (e.g. a standalone BSDF query) use the camera convention.
        camera = ((si.ray_mask & int(mi.RayMask.Camera)) != 0) | (si.ray_mask == 0)
        null = ~camera & (dr.square(at) <= 2e-10)
        ar = dr.maximum(ar, si.min_alpha)
        at = dr.select(null, 0., dr.maximum(at, si.min_alpha))
        sr, st = dr.square(ar) <= 2e-10, dr.square(at) <= 2e-10
        refl = dr.select(sr, mi.Bool(ctx.is_enabled(+flags.DeltaReflection)),
                         mi.Bool(ctx.is_enabled(+flags.GlossyReflection)))
        trans = dr.select(null, mi.Bool(ctx.is_enabled(+flags.Null)),
                 dr.select(st, mi.Bool(ctx.is_enabled(+flags.DeltaTransmission)),
                           mi.Bool(ctx.is_enabled(+flags.GlossyTransmission))))
        r, t = dr.select(refl, r, 0.), dr.select(trans, t, 0.)
        a, b = dr.mean(r), dr.mean(t)
        total = dr.select(a + b > 0., a + b, 1.)
        return r, t, ar, at, sr, st, null, dr.detach(a / total), dr.detach(b / total)

    def sample(self, ctx, si, sample1, sample2, active=True):
        r, t, ar, at, sr, st, null, pr, pt = self._events(ctx, si, active)
        reflected = (sample1 < pr) | (pt == 0.)
        alpha = dr.select(reflected, ar, at)
        specular = dr.select(reflected, sr, st)
        prob = dr.select(reflected, pr, pt)
        dist = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, dr.maximum(alpha, 1e-4))
        wi = dr.mulsign(si.wi, si.wi.z)
        m, _ = dist.sample(wi, sample2)
        m = dr.select(specular, mi.Vector3f(0, 0, 1), m)
        wo = mi.reflect(wi, m)
        pdf, factor = BlenderReflection._density(dist, wi, wo, m)
        live = active & (wi.z > 0.) & (wo.z > 0.) & (prob > 0.) & (specular | (pdf > 0.))
        wo.z = dr.select(reflected, wo.z, -wo.z)
        bs = mi.BSDFSample3f()
        bs.wo = dr.mulsign(wo, si.wi.z)
        geometric = dr.dot(si.n, si.to_world(bs.wo)) * si.wi.z
        live &= (dr.squared_norm(si.n) == 0.) | dr.select(reflected, geometric > 0., geometric < 0.)
        bs.eta = mi.Float(1.)
        bs.pdf = dr.select(live, prob * dr.select(specular, 1., pdf), 0.)
        bs.sampled_component = mi.UInt32(0)
        flags = mi.BSDFFlags
        reflection = dr.select(sr, mi.UInt32(+flags.DeltaReflection),
                               mi.UInt32(+flags.GlossyReflection))
        transmission = dr.select(null, mi.UInt32(+flags.Null),
                         dr.select(st, mi.UInt32(+flags.DeltaTransmission),
                                   mi.UInt32(+flags.GlossyTransmission)))
        bs.sampled_type = dr.select(reflected, reflection, transmission)
        bs.sampled_roughness_squared = dr.select(specular, 0., dr.square(alpha))
        value = dr.select(reflected, r, t) * dr.select(specular, 1., factor)
        return bs, dr.select(live, value / dr.select(live, prob, 1.), mi.Spectrum(0.))

    def eval_pdf(self, ctx, si, wo, active=True):
        r, t, ar, at, sr, st, _, pr, pt = self._events(ctx, si, active)
        wi = dr.mulsign(si.wi, si.wi.z)
        wo = dr.mulsign(mi.Vector3f(wo), si.wi.z)
        reflected = wo.z > 0.
        wo.z = dr.abs(wo.z)
        alpha = dr.select(reflected, ar, at)
        specular = dr.select(reflected, sr, st)
        dist = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, dr.maximum(alpha, 1e-4))
        h = wi + wo
        m = h * dr.rsqrt(dr.maximum(dr.squared_norm(h), 1e-30))
        pdf, factor = BlenderReflection._density(dist, wi, wo, m)
        prob = dr.select(reflected, pr, pt)
        live = active & ~specular & (prob > 0.) & (pdf > 0.)
        value = dr.select(reflected, r, t) * (factor * pdf)
        return dr.select(live, value, mi.Spectrum(0.)), dr.select(live, pdf * prob, 0.)

    def eval(self, ctx, si, wo, active=True):
        return self.eval_pdf(ctx, si, wo, active)[0]

    def pdf(self, ctx, si, wo, active=True):
        return self.eval_pdf(ctx, si, wo, active)[1]

    def eval_null(self, si, active=True):
        _, transmission, _, _, alpha = self._slab(si, active)
        return dr.select(active & (dr.square(alpha) <= 2e-10), transmission, mi.Spectrum(0.))

    def to_string(self):
        return (f'BlenderThinGlass[ior={self.ior}, roughness={self.roughness}, '
                f'color={self.color}, spec_tint={self.spec_tint}]')


mi.register_bsdf('blender_thin_glass', BlenderThinGlass)
