"""Two-sided Glass BSDF, with Blender's unscaled transmission convention."""

import drjit as dr
import mitsuba as mi

from . import cycles_ggx
from .blender_reflection import BlenderReflection
from .lobes import visible_transmission


class BlenderGlass(BlenderReflection):
    """The Glass and Glossy nodes use the same signed tangent axes in Cycles."""

    def __init__(self, props):
        super().__init__(props, metallic=False, glass=True)

    def _eta(self, si, active):
        ior = dr.maximum(self.inputs['ior'].eval_1(si, active), 1e-5)
        return dr.select(si.wi.z > 0., ior, dr.rcp(ior))

    @staticmethod
    def _selection(ctx, fresnel, specular, eta):
        flags = mi.BSDFFlags
        # Cycles switches just the transmission event to the discrete
        # measure when the interface is index-matched.
        delta_t = specular | (dr.abs(eta - 1.) < 1e-4)
        r = dr.select(specular, mi.Bool(ctx.is_enabled(+flags.DeltaReflection)),
                      mi.Bool(ctx.is_enabled(+flags.GlossyReflection)))
        t = dr.select(delta_t, mi.Bool(ctx.is_enabled(+flags.DeltaTransmission)),
                      mi.Bool(ctx.is_enabled(+flags.GlossyTransmission)))
        wr = dr.select(r, fresnel, 0.)
        wt = dr.select(t, 1. - fresnel, 0.)
        return wr, wt, delta_t

    def _tint(self, si, table_alpha2, eta, active):
        color = dr.maximum(self.inputs['color'].eval(si, active), 0.)
        if self.multiscatter:
            rough = dr.sqrt(dr.sqrt(table_alpha2))
            color *= cycles_ggx.transmission(rough, dr.abs(si.wi.z), eta, color)
        return color

    def _event_density(self, dist, wi, wo, m, eta, reflected):
        pr, gr = self._density(dist, wi, wo, m)
        pt, gt = visible_transmission(dist, wi, wo, m, eta, True)
        return dr.select(reflected, pr, pt), dr.select(reflected, gr, gt)

    def sample(self, ctx, si, sample1, sample2, active=True):
        dist, specular, s, c, rough2, table_alpha2 = self._axes(si, active)
        wi = self._rotate(dr.mulsign(si.wi, si.wi.z), s, c)
        m, _ = dist.sample(wi, sample2)
        m = dr.select(specular, mi.Vector3f(0, 0, 1), m)
        eta = self._eta(si, active)
        cosine = dr.dot(wi, m)
        f, cos_t, _, inv_eta = mi.fresnel(cosine, eta)
        wr, wt, delta_t = self._selection(ctx, f, specular, eta)
        total = wr + wt
        reflected = sample1 * total < wr
        delta = dr.select(reflected, specular, delta_t)
        wo = dr.select(reflected, mi.reflect(wi, m), mi.refract(wi, m, cos_t, inv_eta))
        pdf, factor = self._event_density(dist, wi, wo, m, eta, reflected)
        event = dr.select(reflected, wr, wt)
        bs = mi.BSDFSample3f()
        bs.wo = dr.mulsign(self._rotate(wo, -s, c), si.wi.z)
        live = active & (wi.z > 0.) & (cosine > 0.) & (event > 0.)
        live &= dr.select(reflected, wo.z > 0., wo.z < 0.) & (delta | (pdf > 0.))
        geometric = dr.dot(si.n, si.to_world(bs.wo)) * si.wi.z
        live &= (dr.squared_norm(si.n) == 0.) | dr.select(reflected, geometric > 0., geometric < 0.)
        prob = event / dr.select(total > 0., total, 1.)
        bs.pdf = dr.select(live, prob * dr.select(delta, 1., pdf), 0.)
        bs.eta = dr.select(reflected, 1., eta)
        flags = mi.BSDFFlags
        refl_flag = dr.select(specular, mi.UInt32(+flags.DeltaReflection),
                               mi.UInt32(+flags.GlossyReflection))
        trans_flag = dr.select(delta_t, mi.UInt32(+flags.DeltaTransmission),
                                mi.UInt32(+flags.GlossyTransmission))
        bs.sampled_type = dr.select(reflected, refl_flag, trans_flag)
        bs.sampled_component = mi.UInt32(0)
        bs.sampled_roughness_squared = dr.select(delta, 0., rough2)
        tint = self._tint(si, table_alpha2, eta, live)
        weight = tint * total * dr.select(delta, 1., factor)
        return bs, dr.select(live, weight, mi.Spectrum(0.))

    def _eval_glass(self, ctx, si, wo, active):
        dist, specular, s, c, _, table_alpha2 = self._axes(si, active)
        wi = self._rotate(dr.mulsign(si.wi, si.wi.z), s, c)
        wo = self._rotate(dr.mulsign(mi.Vector3f(wo), si.wi.z), s, c)
        eta = self._eta(si, active)
        reflected = wo.z > 0.
        h = wi + wo * dr.select(reflected, 1., eta)
        m = dr.mulsign(h * dr.rsqrt(dr.maximum(dr.squared_norm(h), 1e-30)), h.z)
        f = mi.fresnel(dr.dot(wi, m), eta)[0]
        wr, wt, delta_t = self._selection(ctx, f, specular, eta)
        pdf, factor = self._event_density(dist, wi, wo, m, eta, reflected)
        total = wr + wt
        event = dr.select(reflected, wr, wt)
        live = active & ~dr.select(reflected, specular, delta_t) & (event > 0.) & (pdf > 0.)
        prob = event / dr.select(total > 0., total, 1.)
        return dr.select(live, pdf * prob, 0.), factor * total, table_alpha2, eta, live

    def eval_pdf(self, ctx, si, wo, active=True):
        pdf, factor, table_alpha2, eta, live = self._eval_glass(ctx, si, wo, active)
        tint = self._tint(si, table_alpha2, eta, live)
        return dr.select(live, tint * (pdf * factor), mi.Spectrum(0.)), pdf

    def pdf(self, ctx, si, wo, active=True):
        return self._eval_glass(ctx, si, wo, active)[0]

    def to_string(self):
        return (f'BlenderGlass[distribution={self.distribution}, '
                f'multiscatter={self.multiscatter}, inputs={self.inputs}]')


mi.register_bsdf('blender_glass', BlenderGlass)
