# SPDX-FileCopyrightText: Contributors to the MaterialX Project
# SPDX-License-Identifier: Apache-2.0
# Upstream license and source attribution are in tables/NOTICE-materialx.txt.
"""Opt-in RGB direct-closure model for MaterialX 1.39.6 opaque dielectric film."""

import math

import drjit as dr
import mitsuba as mi

from .blender_reflection import BlenderReflection
from .openpbr import modulated_ior


def _bare_fresnel(cosine, eta):
    # Dielectric Fresnel from mx_microfacet_specular.glsl.
    g = dr.safe_sqrt(dr.square(eta) + dr.square(cosine) - 1.)
    a = g - cosine
    b = g + cosine
    return .5 * dr.square(a / b) * (1. + dr.square((b * cosine - 1.) / (a * cosine + 1.)))


def _polarized(cosine, eta, conductor_form):
    # The film's lower interface uses the conductor formulas with k=0.
    cosine2 = dr.square(cosine)
    sine2 = 1. - cosine2
    determinant = dr.square(eta) - sine2
    determinant = dr.abs(determinant) if conductor_form else dr.maximum(determinant, 0.)
    amplitude = 2. * dr.safe_sqrt(determinant if not conductor_form
                                  else dr.maximum(dr.square(eta) - sine2, 0.)) * cosine
    s = (determinant + cosine2 - amplitude) / (determinant + cosine2 + amplitude)
    p_sum = cosine2 * determinant + dr.square(sine2)
    p_delta = amplitude * sine2
    return s * (p_sum - p_delta) / (p_sum + p_delta), s


def _sensitivity(path_meters, phase_shift):
    phase = (2. * dr.pi) * path_meters
    weight = mi.Color3f(5.4856e-13, 4.4201e-13, 5.2481e-13)
    frequency = mi.Color3f(1.6810e6, 1.7953e6, 2.2084e6)
    variance = mi.Color3f(4.3278e9, 9.3046e9, 6.6121e9)
    xyz = (weight * dr.sqrt((2. * dr.pi) * variance)
           * dr.cos(frequency * phase + phase_shift) * dr.exp(-variance * dr.square(phase)))
    xyz.x += (9.7470e-14 * math.sqrt(2. * math.pi * 4.5282e9)
              * dr.cos(2.2399e6 * phase + phase_shift) * dr.exp(-4.5282e9 * dr.square(phase)))
    return xyz / 1.0685e-7


def _film_fresnel(cosine, eta, film_ior, depth_nm):
    """MaterialX Airy response, including its neutral-E RGB conversion."""
    film_cosine = dr.safe_sqrt(1. - (1. - dr.square(cosine)) / dr.square(film_ior))
    first_p, first_s = _polarized(cosine, film_ior, False)
    second_p, second_s = _polarized(film_cosine, eta / film_ior, True)
    discriminant = dr.square(eta) - dr.square(film_ior) * (1. - dr.square(film_cosine))
    real = dr.safe_sqrt(discriminant)
    imaginary = dr.safe_sqrt(-discriminant)
    phase_s = dr.atan2(2. * film_ior * imaginary * film_cosine,
                      dr.square(real) + dr.square(imaginary) - dr.square(film_ior * film_cosine))
    phase_p = dr.atan2(-2. * film_ior * dr.square(eta) * film_cosine * imaginary,
                      dr.square(dr.square(eta) * film_cosine)
                      - dr.square(film_ior) * (dr.square(real) + dr.square(imaginary)))
    brewster = dr.rcp(dr.sqrt(1. + dr.square(film_ior)))
    phase_p += dr.select(cosine < brewster, 0., dr.pi)
    phase_s += dr.pi
    path = 2. * film_ior * film_cosine * (depth_nm * 1.e-9)

    def airy(first, second, phase):
        transmission = 1. - first
        product = dr.maximum(first * second, 0.)
        amplitude = dr.sqrt(product)
        reflected = mi.Spectrum(dr.square(transmission) * second / dr.maximum(1. - product, 1.e-8))
        modulation = reflected - transmission
        for order in (1., 2.):
            modulation *= amplitude
            reflected += 2. * modulation * _sensitivity(order * path, order * phase)
        return first + reflected

    xyz = .5 * (airy(first_p, second_p, phase_p) + airy(first_s, second_s, phase_s))
    rgb = mi.Spectrum(2.3706743 * xyz.x - .9000405 * xyz.y - .4706338 * xyz.z,
                      -.5138850 * xyz.x + 1.4253036 * xyz.y + .0885814 * xyz.z,
                      .0052982 * xyz.x - .0146949 * xyz.y + 1.0093968 * xyz.z)
    return dr.clip(rgb, 0., 1.)


def _ggx_fit(cosine, alpha, f0):
    x, y = cosine, alpha
    x2, y2 = dr.square(x), dr.square(y)
    r = (mi.Vector4f(.1003, .9345, 1., 1.)
         + mi.Vector4f(-.6303, -2.323, -1.765, .2281) * x
         + mi.Vector4f(9.748, 2.229, 8.263, 15.94) * y
         + mi.Vector4f(-2.038, -3.748, 11.53, -55.83) * x * y
         + mi.Vector4f(29.34, 1.424, 28.96, 13.08) * x2
         + mi.Vector4f(-8.245, -.7684, -7.507, 41.26) * y2
         + mi.Vector4f(-26.44, 1.436, -36.11, 54.9) * x2 * y
         + mi.Vector4f(19.99, .2913, 15.86, 300.2) * x * y2
         + mi.Vector4f(-5.448, .6286, 33.37, -285.1) * x2 * y2)
    return f0 * dr.clip(r.x / r.z, 0., 1.) + dr.clip(r.y / r.w, 0., 1.)


def _color(props, name, default):
    value = props.get(name, default)
    if isinstance(value, (int, float)):
        value = (float(value),) * 3
    elif isinstance(value, (mi.ScalarColor3f, mi.ScalarColor3d)):
        value = tuple(value)
    else:
        raise ValueError(f'{name} must be a literal RGB value.')
    if not all(0. <= v <= 1. for v in value):
        raise ValueError(f'{name} must be in [0, 1].')
    return mi.Spectrum(*value)


class MaterialXOpaqueFilm(mi.BSDF):
    """Isotropic dielectric over a Lambertian base, with coverage as a Field."""

    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized or mi.variant().startswith('scalar'):
            raise ValueError('MaterialXOpaqueFilm requires unpolarized JIT RGB.')

        def uniform(name, default, lo, hi):
            value = props.get(name, default)
            if not isinstance(value, (int, float)) or not lo <= value <= hi:
                raise ValueError(f'{name} must be a literal in [{lo}, {hi}].')
            return float(value)

        roughness = uniform('specular_roughness', .3, .05, 1.)
        self.alpha_value = roughness**2
        self.film_ior = uniform('thin_film_ior', 1.4, 1., 3.)
        self.depth_nm = 1000. * uniform('thin_film_thickness', .5, 1.e-6, 5.)
        ior = uniform('specular_ior', 1.5, 1.05, 3.)
        weight = uniform('specular_weight', 1., .01, 1.)
        self.eta = modulated_ior(ior, weight)
        self.f0 = dr.square((self.eta - 1.) / (self.eta + 1.))
        self.film_f0 = _film_fresnel(mi.Float(1.), self.eta, self.film_ior, self.depth_nm)
        self.tint = _color(props, 'specular_color', 1.)
        base = _color(props, 'base_color', .8)
        base_weight = uniform('base_weight', 1., 0., 1.)
        # MaterialX's roughness-zero compensated diffuse has a color^2 * EPS term.
        self.base = (base + dr.square(base) * 1.e-8) * base_weight
        coverage = props.get('thin_film_weight', 0.)
        if isinstance(coverage, (float, int)) and not 0. <= coverage <= 1.:
            raise ValueError('thin_film_weight must be in [0, 1].')
        self.coverage = props.get_unbounded_texture('thin_film_weight', 0.)
        flags = mi.BSDFFlags
        common = flags.FrontSide | flags.SpatiallyVarying | flags.NonSymmetric
        self.m_components = [flags.GlossyReflection | common, flags.DiffuseReflection | common]
        self.m_flags = self.m_components[0] | self.m_components[1]

    def traverse(self, callback):
        callback.put('thin_film_weight', self.coverage, mi.ParamFlags.Differentiable)

    @staticmethod
    def _component_weights(ctx):
        spec = float(ctx.is_enabled(+mi.BSDFFlags.GlossyReflection, 0))
        diffuse = float(ctx.is_enabled(+mi.BSDFFlags.DiffuseReflection, 1))
        return spec, diffuse

    def _density(self, wi, wo):
        summed = wi + wo
        half = summed * dr.rsqrt(dr.maximum(dr.squared_norm(summed), 1.e-16))
        dist = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, self.alpha_value)
        spec_pdf, masking = BlenderReflection._density(dist, wi, wo, half)
        return half, spec_pdf, masking

    def _evaluate(self, ctx, si, wo, active):
        wi = si.wi
        half, spec_pdf, masking = self._density(wi, wo)
        spec, diffuse = self._component_weights(ctx)
        pdf = (spec * spec_pdf + diffuse * wo.z * dr.inv_pi) / max(spec + diffuse, 1.)

        # The released GLSL attenuates the substrate using its view cosine.
        # Importance transport uses the transposed BRDF with the same output
        # cosine convention. The sampling proposal is valid in either mode.
        layer_mu = wi.z if ctx.mode == mi.TransportMode.Radiance else wo.z
        layer_mu = dr.clip(layer_mu, 1.e-6, 1.)
        cosine = dr.clip(dr.dot(wi, half), 1.e-6, 1.)
        ess = _ggx_fit(layer_mu, self.alpha_value, 1.)
        gain = (1. - ess) / ess
        bare_compensation = 1. + (self.f0 + (1. - self.f0) / 21.) * gain
        film_compensation = 1. + (self.film_f0 + (1. - self.film_f0) / 21.) * gain
        coverage = dr.clip(self.coverage.eval_1(si, active), 0., 1.)
        # The generated direct-reflection BSDF keeps the bare F0 fit for
        # substrate attenuation, even on the covered part.
        compensation = dr.lerp(bare_compensation, film_compensation, coverage)
        remaining = dr.maximum(1. - _ggx_fit(layer_mu, self.alpha_value, self.f0) * compensation, 0.)
        bare = _bare_fresnel(cosine, self.eta) * bare_compensation
        covered = _film_fresnel(cosine, self.eta, self.film_ior, self.depth_nm) * film_compensation
        reflected = spec * dr.lerp(bare, covered, coverage) * (spec_pdf * masking) * self.tint
        substrate = diffuse * remaining * self.base * (wo.z * dr.inv_pi)
        live = active & (wi.z > 1.e-6) & (wo.z > 1.e-6)
        return dr.select(live, reflected + substrate, 0.), dr.select(live, pdf, 0.)

    def eval(self, ctx, si, wo, active=True):
        return self._evaluate(ctx, si, wo, active)[0]

    def eval_pdf(self, ctx, si, wo, active=True):
        return self._evaluate(ctx, si, wo, active)

    def pdf(self, ctx, si, wo, active=True):
        spec, diffuse = self._component_weights(ctx)
        _, spec_pdf, _ = self._density(si.wi, wo)
        pdf = (spec * spec_pdf + diffuse * wo.z * dr.inv_pi) / max(spec + diffuse, 1.)
        return dr.select(active & (si.wi.z > 1.e-6) & (wo.z > 1.e-6), pdf, 0.)

    def sample(self, ctx, si, sample1, sample2, active=True):
        spec, diffuse = self._component_weights(ctx)
        sample_specular = (sample1 < spec / max(spec + diffuse, 1.)) | (spec > 0. and diffuse == 0.)
        dist = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, self.alpha_value)
        normal, _ = dist.sample(si.wi, sample2)
        wo = dr.select(sample_specular, mi.reflect(si.wi, normal),
                       mi.warp.square_to_cosine_hemisphere(sample2))
        bs = mi.BSDFSample3f()
        bs.wo = wo
        bs.eta = mi.Float(1.)
        bs.sampled_type = dr.select(sample_specular, mi.UInt32(+mi.BSDFFlags.GlossyReflection),
                                    mi.UInt32(+mi.BSDFFlags.DiffuseReflection))
        bs.sampled_component = dr.select(sample_specular, mi.UInt32(0), mi.UInt32(1))
        bs.sampled_roughness_squared = dr.select(sample_specular, self.alpha_value**2, 0.)
        value, bs.pdf = self._evaluate(ctx, si, wo, active)
        return bs, value / dr.select(bs.pdf > 0., bs.pdf, 1.)

    def to_string(self):
        return f'MaterialXOpaqueFilm[alpha={self.alpha_value}, depth_nm={self.depth_nm}]'


mi.register_bsdf('materialx_opaque_film', MaterialXOpaqueFilm)
