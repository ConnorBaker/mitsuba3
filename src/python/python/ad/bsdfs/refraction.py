"""Transmission-only microfacet interfaces, with no Fresnel attenuation.

The existing `refraction` plugin accepts Beckmann alpha and applies Mitsuba's
radiance scale. `blender_refraction` accepts the Blender roughness socket,
uses correlated Smith masking, and omits the radiance scale. Both reject
total internal reflection. A matched interface is a transmission event
and still spends a bounce, as distinct from a Transparent BSDF.
"""

import drjit as dr
import mitsuba as mi

from .lobes import microfacet_shadow_masking


class RefractionBSDF(mi.BSDF):
    def __init__(self, props, *, cycles=False):
        super().__init__(props)
        self.cycles = cycles
        if cycles and (not mi.is_rgb or mi.is_polarized):
            raise ValueError('blender_refraction requires an unpolarized JIT RGB variant.')
        name = str(props.get('distribution', 'ggx' if cycles else 'beckmann'))
        distributions = {'ggx': mi.MicrofacetType.GGX, 'beckmann': mi.MicrofacetType.Beckmann}
        if name not in distributions:
            raise ValueError(f'Unsupported refraction distribution {name!r}.')
        self.distribution = distributions[name]
        self.color = props.get_unbounded_texture('color', 1.)
        self.roughness = props.get_unbounded_texture('roughness', 0.)
        self.ior = props.get_unbounded_texture('ior', 1.45)

        # One field may contain both polished and rough regions.
        self.m_flags = (mi.BSDFFlags.GlossyTransmission | mi.BSDFFlags.DeltaTransmission |
                        mi.BSDFFlags.FrontSide | mi.BSDFFlags.BackSide)
        self.m_components = [self.m_flags]

    def _interface(self, si, active):
        # Mirror the incident side to +z and orient the relative IOR once.
        wi = dr.mulsign(si.wi, si.wi.z)
        ior = dr.maximum(self.ior.eval_1(si, active), 1e-5)
        eta = dr.select(si.wi.z > 0., ior, dr.rcp(ior))
        alpha = self.roughness.eval_1(si, active)
        if self.cycles:
            alpha = dr.maximum(dr.minimum(dr.square(alpha), 1.), si.min_alpha)
        specular = dr.square(alpha) <= 2e-10 if self.cycles else alpha <= 0.
        delta = specular | (dr.abs(eta - 1.) < (1e-4 if self.cycles else 1e-6))
        # The native VNDF sampler uses a 1e-4 floor. Polished samples take
        # the exact plane normal and do not use the continuous density.
        distribution = mi.MicrofacetDistribution(self.distribution, dr.maximum(alpha, 1e-4))
        return wi, eta, distribution, specular, delta

    def _rough(self, distribution, wi, wo, m, eta):
        # Visible-normal density transformed from m to wo. The factor
        # 1 / (1 + lambda_i) cancels in eval / pdf, leaving G / G_i.
        cos_i, cos_o = dr.dot(wi, m), dr.dot(wo, m)
        denom = dr.square(cos_i + eta * cos_o)
        valid = (wi.z > 0) & (wo.z < 0) & (cos_i > 0) & (cos_o < 0) & (denom > 0)
        jacobian = dr.square(eta) * dr.abs(cos_o) / dr.select(valid, denom, 1.)
        pdf = distribution.pdf(wi, m) * jacobian
        g, gi = microfacet_shadow_masking(distribution, wi, wo, m, self.cycles)
        valid &= (gi > 0) & (pdf > 0)
        return dr.select(valid, pdf, 0.), dr.select(valid, g / dr.select(valid, gi, 1.), 0.)

    def _weight(self, ctx, si, eta, factor, live):
        if not self.cycles and ctx.mode == mi.TransportMode.Radiance:
            factor /= dr.square(eta)
        value = dr.select(live, self.color.eval(si, live) * factor, mi.UnpolarizedSpectrum(0.))
        return mi.mueller.depolarizer(value) if mi.is_polarized else value

    def sample(self, ctx, si, sample1, sample2, active=True):
        wi, eta, distribution, specular, delta = self._interface(si, active)
        m, _ = distribution.sample(wi, sample2)
        m = dr.select(specular, mi.Vector3f(0, 0, 1), m)
        dot = dr.dot(wi, m)
        fresnel, cos_t, _, inv_eta = mi.fresnel(dot, eta)
        wo = mi.refract(wi, m, cos_t, inv_eta)
        pdf, factor = self._rough(distribution, wi, wo, m, eta)
        enabled = dr.select(delta,
            mi.Bool(ctx.is_enabled(+mi.BSDFFlags.DeltaTransmission)),
            mi.Bool(ctx.is_enabled(+mi.BSDFFlags.GlossyTransmission)))
        live = (enabled & active & (wi.z > 0) & (dot > 0) &
                (fresnel < 1.) & (wo.z < 0) & (delta | (pdf > 0)))
        bs = mi.BSDFSample3f()
        bs.wo = dr.mulsign(wo, si.wi.z)
        if self.cycles:
            # Cycles tests the geometric horizon only while sampling.
            # Synthetic interactions can omit a geometric normal.
            geometric = dr.dot(si.n, si.to_world(bs.wo)) * si.wi.z
            live &= (dr.squared_norm(si.n) == 0.) | (geometric < 0.)
        bs.eta = eta
        bs.pdf = dr.select(live, dr.select(delta, 1., pdf), 0.)
        bs.sampled_component = mi.UInt32(0)
        bs.sampled_type = dr.select(delta, mi.UInt32(+mi.BSDFFlags.DeltaTransmission),
                                    mi.UInt32(+mi.BSDFFlags.GlossyTransmission))
        bs.sampled_roughness_squared = dr.select(delta, 0., dr.square(distribution.alpha_u()))
        return bs, self._weight(ctx, si, eta, dr.select(delta, 1., factor), live)

    def _density(self, ctx, si, wo, active):
        wi, eta, distribution, _, delta = self._interface(si, active)
        wo = dr.mulsign(mi.Vector3f(wo), si.wi.z)
        h = wi + eta * wo
        h2 = dr.squared_norm(h)
        m = dr.mulsign(h * dr.rsqrt(dr.select(h2 > 0, h2, 1.)), h.z)
        pdf, factor = self._rough(distribution, wi, wo, m, eta)
        fresnel = mi.fresnel(dr.dot(wi, m), eta)[0]
        live = (~delta & active & (pdf > 0) & (fresnel < 1.) &
                ctx.is_enabled(+mi.BSDFFlags.GlossyTransmission))
        return dr.select(live, pdf, 0.), factor, eta, live

    def eval_pdf(self, ctx, si, wo, active=True):
        pdf, factor, eta, live = self._density(ctx, si, wo, active)
        return self._weight(ctx, si, eta, factor * pdf, live), pdf

    def eval(self, ctx, si, wo, active=True):
        return self.eval_pdf(ctx, si, wo, active)[0]

    def pdf(self, ctx, si, wo, active=True):
        return self._density(ctx, si, wo, active)[0]

    def traverse(self, cb):
        cb.put('color', self.color, mi.ParamFlags.Differentiable)
        cb.put('roughness', self.roughness, mi.ParamFlags.Differentiable)
        cb.put('ior', self.ior, mi.ParamFlags.Differentiable | mi.ParamFlags.Discontinuous)

    def to_string(self):
        return (f'RefractionBSDF[cycles={self.cycles}, distribution={self.distribution}, '
                f'ior={self.ior}, roughness={self.roughness}, color={self.color}]')


mi.register_bsdf('refraction', RefractionBSDF)
mi.register_bsdf('blender_refraction', lambda props: RefractionBSDF(props, cycles=True))
