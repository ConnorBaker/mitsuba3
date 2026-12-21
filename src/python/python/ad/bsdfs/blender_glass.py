"""Two-sided Glass BSDF, with Blender's unscaled transmission convention."""

from typing import NamedTuple

import drjit as dr
import mitsuba as mi

from . import cycles_ggx, cycles_thin_film
from .blender_reflection import BlenderReflection
from .common import spectral_color
from .lobes import visible_transmission


class FilmFresnel(NamedTuple):
    reflection: mi.Spectrum
    tint: mi.Spectrum
    covered: mi.Bool
    valid: mi.Bool


class BlenderGlass(BlenderReflection):
    """The Glass and Glossy nodes use the same signed tangent axes in Cycles."""

    supports_thin_film_ggx = True
    supports_isotropic_glass_correction = True

    def __init__(self, props):
        super().__init__(props, metallic=False, glass=True)
        self.film_table = None
        if 'thin_film_thickness' in props:
            if mi.is_spectral:
                raise ValueError('Glass thin film uses the Cycles RGB interference table.')
            if str(props.get('distribution', 'ggx')) != 'ggx' or self.has_anisotropy:
                raise ValueError('Glass thin film requires isotropic single-scatter GGX.')
            self.inputs['thin_film_thickness'] = props.get_unbounded_texture('thin_film_thickness')
            self.inputs['thin_film_ior'] = props.get_unbounded_texture('thin_film_ior', 1.33)
            self.film_table = cycles_thin_film.prepare(props)

    def _film(self, si, side, cosine, eta, f, active):
        if self.film_table is None:
            return f, None
        depth = self.inputs['thin_film_thickness'].eval_1(si, active)
        film_ior = dr.maximum(self.inputs['thin_film_ior'].eval_1(si, active), 1.e-5)
        film_ior *= dr.select(side > 0., 1., eta)
        f0 = dr.square((eta - 1.) / (eta + 1.))
        rgb = cycles_thin_film.dielectric(cosine, eta, f0,
                                         (depth, film_ior, self.film_table), f)
        tint = dr.maximum(self.inputs['color'].eval(si, active), 0.)
        covered = depth > cycles_thin_film.CUTOFF
        tint_mean = dr.mean(tint)
        has_energy = tint_mean > 0.
        # Cycles chooses the event from the mean of the tinted coefficient.
        reflected = dr.mean(tint * rgb) / dr.select(has_energy, tint_mean, 1.)
        probability = dr.select(covered, dr.clip(reflected, 0., 1.), f)
        return probability, FilmFresnel(rgb, tint, covered, has_energy | ~covered)

    @staticmethod
    def _covered_weight(film, reflected, prob):
        coefficient = dr.select(reflected, film.reflection, 1. - film.reflection)
        return film.tint * (coefficient / dr.select(prob > 0., prob, 1.))

    def _eta(self, si, side, active):
        ior = dr.maximum(self.inputs['ior'].eval_1(si, active), 1e-5)
        return dr.select(side > 0., ior, dr.rcp(ior))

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

    def _tint(self, si, cos_i, table_alpha2, eta, active):
        color = dr.maximum(spectral_color(self.inputs['color'], si, active), 0.)
        if self.multiscatter:
            rough = dr.sqrt(dr.sqrt(table_alpha2))
            color *= cycles_ggx.transmission(rough, dr.abs(cos_i), eta, color)
        return color

    def _event_density(self, dist, wi, wo, m, eta, reflected):
        pr, gr = self._density(dist, wi, wo, m)
        pt, gt = visible_transmission(dist, wi, wo, m, eta, True)
        return dr.select(reflected, pr, pt), dr.select(reflected, gr, gt)

    def sample(self, ctx, si, sample1, sample2, active=True):
        dist, specular, s, c, rough2, table_alpha2 = self._axes(si, active)
        wi, side, frame, active = self._sample_frame(si, s, c, active)
        m, _ = dist.sample(wi, sample2)
        m = dr.select(specular, mi.Vector3f(0, 0, 1), m)
        eta = self._eta(si, side, active)
        cosine = dr.dot(wi, m)
        f, cos_t, _, inv_eta = mi.fresnel(cosine, eta)
        f, film = self._film(si, side, cosine, eta, f, active)
        wr, wt, delta_t = self._selection(ctx, f, specular, eta)
        total = wr + wt
        reflected = sample1 * total < wr
        delta = dr.select(reflected, specular, delta_t)
        wo = dr.select(reflected, mi.reflect(wi, m), mi.refract(wi, m, cos_t, inv_eta))
        pdf, factor = self._event_density(dist, wi, wo, m, eta, reflected)
        event = dr.select(reflected, wr, wt)
        bs = mi.BSDFSample3f()
        bs.wo = self._sample_direction(si, s, c, side, frame, wo)
        live = active & (wi.z > 0.) & (cosine > 0.) & (event > 0.)
        live &= dr.select(reflected, wo.z > 0., wo.z < 0.) & (delta | (pdf > 0.))
        if film is not None:
            live &= film.valid
        geometric = dr.dot(si.n, si.to_world(bs.wo)) * side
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
        tint = self._tint(si, wi.z, table_alpha2, eta, live) if film is None else film.tint
        weight = tint * total
        if film is not None:
            weight = dr.select(film.covered, self._covered_weight(film, reflected, prob), weight)
        weight *= dr.select(delta, 1., factor)
        return bs, dr.select(live, weight, mi.Spectrum(0.))

    def _eval_glass(self, ctx, si, wo, active):
        dist, specular, s, c, _, table_alpha2 = self._axes(si, active)
        wi, wo, side, active = self._eval_frame(si, wo, s, c, active)
        eta = self._eta(si, side, active)
        reflected = wo.z > 0.
        h = wi + wo * dr.select(reflected, 1., eta)
        m = dr.mulsign(h * dr.rsqrt(dr.maximum(dr.squared_norm(h), 1e-30)), h.z)
        cosine = dr.dot(wi, m)
        f = mi.fresnel(cosine, eta)[0]
        f, film = self._film(si, side, cosine, eta, f, active)
        wr, wt, delta_t = self._selection(ctx, f, specular, eta)
        pdf, factor = self._event_density(dist, wi, wo, m, eta, reflected)
        total = wr + wt
        event = dr.select(reflected, wr, wt)
        live = active & ~dr.select(reflected, specular, delta_t) & (event > 0.) & (pdf > 0.)
        if film is not None:
            live &= film.valid
        prob = event / dr.select(total > 0., total, 1.)
        return (dr.select(live, pdf * prob, 0.), factor, table_alpha2,
                eta, live, film, reflected, total, prob, wi.z)

    def eval_pdf(self, ctx, si, wo, active=True):
        pdf, factor, table_alpha2, eta, live, film, reflected, total, prob, cos_i = (
            self._eval_glass(ctx, si, wo, active))
        tint = self._tint(si, cos_i, table_alpha2, eta, live) if film is None else film.tint
        value = tint * (pdf * (factor * total))
        if film is not None:
            covered = self._covered_weight(film, reflected, prob) * (pdf * factor)
            value = dr.select(film.covered, covered, value)
        return dr.select(live, value, mi.Spectrum(0.)), pdf

    def pdf(self, ctx, si, wo, active=True):
        return self._eval_glass(ctx, si, wo, active)[0]

    def to_string(self):
        return (f'BlenderGlass[distribution={self.distribution}, '
                f'multiscatter={self.multiscatter}, inputs={self.inputs}]')


mi.register_bsdf('blender_glass', BlenderGlass)
