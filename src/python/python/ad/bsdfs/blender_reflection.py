# SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
"""Single reflective closures for Blender Glossy and Metallic.

Both nodes sample the native visible-normal distribution. Their anisotropy
controls have different meanings in Cycles, as do their Fresnel curves.
"""

import drjit as dr
import mitsuba as mi

from .common import is_active, spectral_color, tangent_frame
from . import cycles_ggx, cycles_layers
from .lobes import fresnel_f82_average, fresnel_f82_tint, microfacet_shadow_masking


class BlenderReflection(mi.BSDF):
    supports_isotropic_bump_correction = True

    def __init__(self, props, *, metallic, glass=False):
        super().__init__(props)
        if mi.is_polarized or not (mi.is_rgb or mi.is_spectral):
            raise ValueError('Blender reflective closures require unpolarized RGB or spectral transport.')
        if mi.is_spectral and metallic:
            raise ValueError('Standalone Blender Metallic requires RGB parameters.')
        self.metallic = metallic
        distribution = str(props.get('distribution', 'multi_ggx' if metallic else 'ggx'))
        if distribution not in ('ggx', 'multi_ggx', 'beckmann'):
            raise ValueError(f'Unsupported Blender distribution {distribution!r}.')
        self.multiscatter = distribution == 'multi_ggx'
        self.distribution = (mi.MicrofacetType.Beckmann if distribution == 'beckmann'
                             else mi.MicrofacetType.GGX)
        if self.multiscatter:
            self._ggx_tables = cycles_ggx.prepare(glass=glass)

        self.has_anisotropy = is_active(props, 'anisotropy')
        # Older scenes omit the property and use the smooth incident side.
        self.geometric_incident = ('bump_map_correction' in props and not self.has_anisotropy)
        self.bump_map_correction = bool(props.get('bump_map_correction', False))
        if self.bump_map_correction and self.has_anisotropy:
            raise ValueError('This reflection normal correction requires an isotropic lobe.')
        self.inputs = {}
        defaults = {'roughness': .5, 'anisotropy': 0., 'rotation': 0.}
        if glass:
            self.fresnel = 'glass'
            defaults.update(roughness=0., color=1., ior=1.5)
        elif metallic:
            self.fresnel = str(props.get('fresnel', 'f82'))
            if self.fresnel == 'f82':
                defaults.update(base_color=.5, edge_tint=1.)
            elif self.fresnel == 'conductor':
                defaults.update(ior=1., extinction=1.)
            else:
                raise ValueError(f'Unsupported Metallic Fresnel model {self.fresnel!r}.')
        else:
            self.fresnel = 'constant'
            defaults.update(color=.8)
        for name, default in defaults.items():
            self.inputs[name] = props.get_unbounded_texture(name, default)

        flags = (mi.BSDFFlags.GlossyReflection | mi.BSDFFlags.DeltaReflection |
                 mi.BSDFFlags.FrontSide | mi.BSDFFlags.BackSide)
        if glass:
            flags |= (mi.BSDFFlags.GlossyTransmission | mi.BSDFFlags.DeltaTransmission |
                      mi.BSDFFlags.NonSymmetric)
        if self.has_anisotropy:
            flags |= mi.BSDFFlags.Anisotropic
        self.m_components = [flags]
        self.m_flags = flags

    def traverse(self, cb):
        for name, field in self.inputs.items():
            flags = mi.ParamFlags.Differentiable
            if name in ('roughness', 'anisotropy', 'rotation', 'ior'):
                flags |= mi.ParamFlags.Discontinuous
            cb.put(name, field, flags)

    def _axes(self, si, active):
        alpha = dr.square(dr.clip(self.inputs['roughness'].eval_1(si, active), 0., 1.))
        if self.has_anisotropy:
            a = self.inputs['anisotropy'].eval_1(si, active)
            angle = self.inputs['rotation'].eval_1(si, active) * (2. * dr.pi)
            sine, cosine = dr.sincos(dr.mulsign(angle, si.wi.z))
            if self.metallic:
                scale = dr.rsqrt(1. - .9 * dr.clip(a, 0., 1.))
            else:
                a = dr.clip(a, -.99, .99)
                scale = dr.select(a < 0., dr.rcp(1. + a), 1. - a)
                scale = dr.select(dr.abs(a) <= 1e-4, 1., scale)
        else:
            sine, cosine, scale = 0., 1., 1.
        u = dr.minimum(alpha * scale, 1.)
        v = dr.minimum(alpha / scale, 1.)
        # Cycles computes compensation at closure setup, before the path
        # roughness floor is applied by bsdf_microfacet_blur.
        table_alpha2 = u * v
        u = dr.maximum(u, si.min_alpha)
        v = dr.maximum(v, si.min_alpha)
        delta = u * v <= 2e-10
        dist = mi.MicrofacetDistribution(self.distribution, dr.maximum(u, 1e-4),
                                         dr.maximum(v, 1e-4))
        return dist, delta, sine, cosine, u * v, table_alpha2

    @staticmethod
    def _rotate(v, s, c):
        return mi.Vector3f(c * v.x + s * v.y, c * v.y - s * v.x, v.z)

    @staticmethod
    def _incident_side(si):
        # Cycles faces both smooth and geometric normals according to the
        # geometric incident side, including at grazing shading normals.
        geometric = si.to_local(mi.Vector3f(si.n))
        shape_type = (si.shape.shape_type()
                      if dr.is_jit_v(mi.Float) or si.shape is not None else 0)
        mesh_or_unbound = (shape_type == 0) | ((shape_type & int(mi.ShapeType.Mesh)) != 0)
        eligible = mesh_or_unbound & (dr.squared_norm(geometric) > 0.)
        geometric_side = dr.select(dr.dot(geometric, si.wi) < 0., -1., 1.)
        side = dr.select(eligible, geometric_side, dr.mulsign(mi.Float(1.), si.wi.z))
        return side, eligible, geometric

    def _uncorrected_wi(self, si, s, c, active):
        if self.geometric_incident:
            # Cycles faces Ng and N together before it tests the material
            # flag. With correction disabled an incoming ray behind N has
            # no lobe. Accepted rays already use the correct smooth side.
            side, _, _ = self._incident_side(si)
            active = active & (side * si.wi.z > 0.)
        return self._rotate(dr.mulsign(si.wi, si.wi.z), s, c), active

    def _reflection_frame(self, si):
        normal = mi.Vector3f(0., 0., 1.)
        side, eligible, geometric = self._incident_side(si)
        ng = dr.select(eligible, geometric, normal)
        corrected = cycles_layers.valid_reflection_normal(normal, ng, side * si.wi)
        return side, eligible, tangent_frame(corrected, mi.Vector3f(1., 0., 0.))

    def _sample_frame(self, si, s, c, active):
        if self.bump_map_correction:
            side, _, frame = self._reflection_frame(si)
            return frame.to_local(side * si.wi), side, frame, active
        wi, active = self._uncorrected_wi(si, s, c, active)
        return wi, si.wi.z, None, active

    def _sample_direction(self, si, s, c, side, frame, wo):
        if self.bump_map_correction:
            return side * frame.to_world(wo)
        return dr.mulsign(self._rotate(wo, -s, c), si.wi.z)

    def _eval_frame(self, si, wo, s, c, active):
        if self.bump_map_correction:
            side, _, frame = self._reflection_frame(si)
            wo = side * mi.Vector3f(wo)
            original_cos = wo.z
            wi, wo = frame.to_local(side * si.wi), frame.to_local(wo)
            # Cycles bump_shadowing_term's eval-side hemisphere test.
            # Its separate soft term does not apply to glossy closures.
            active = active & (original_cos * frame.n.z * wo.z >= 0.)
        else:
            side = si.wi.z
            wi, active = self._uncorrected_wi(si, s, c, active)
            wo = self._rotate(dr.mulsign(mi.Vector3f(wo), si.wi.z), s, c)
        return wi, wo, side, active

    def _color(self, si, mu, wi_cos, roughness2, active):
        def read(name):
            field = self.inputs[name]
            if mi.is_spectral:
                return spectral_color(field, si, active)
            return field.eval_3(si, active)

        if self.fresnel == 'constant':
            color = average = read('color')
        elif self.fresnel == 'f82':
            f0 = dr.clip(read('base_color'), 0., 1.)
            tint = dr.clip(read('edge_tint'), 0., 1.)
            color = fresnel_f82_tint(mu, f0, tint)
            if self.multiscatter:
                average = fresnel_f82_average(f0, tint)
        else:
            n = dr.maximum(read('ior'), 0.)
            k = dr.maximum(read('extinction'), 0.)
            complex_t = dr.replace_shape_t(mi.Float, (2, -1), 'complex')

            def conductor(cosine):
                # The renderer exposes its conductor Fresnel per wavelength.
                return mi.Color3f(*(mi.fresnel_conductor(mi.Float(cosine), complex_t(ni, ki))
                                    for ni, ki in zip(n, k)))

            color = conductor(mu)
            if self.multiscatter:
                # Cycles fits the physical curve at 0 and ~82 degrees to
                # obtain its cosine-weighted single-scatter average.
                f0, f82 = conductor(1.), conductor(1. / 7.)
                b = (dr.lerp(f0, 1., (6. / 7.) ** 5) - f82) * (7. / (6. / 7.) ** 6)
                average = dr.clip(dr.lerp(f0, 1., 1. / 21.) - b / 126., 0., 1.)
        if self.multiscatter:
            r = dr.sqrt(dr.sqrt(roughness2))
            scale, _ = cycles_ggx.reflection(r, wi_cos, average)
            color = color * scale
        return mi.Spectrum(color)

    @staticmethod
    def _density(dist, wi, wo, m):
        dot = dr.dot(wi, m)
        valid = (wi.z > 0.) & (wo.z > 0.) & (dot > 0.)
        pdf = dist.pdf(wi, m) / (4. * dr.select(valid, dot, 1.))
        g, gi = microfacet_shadow_masking(dist, wi, wo, m, True)
        valid &= (gi > 0.) & (pdf > 0.)
        return dr.select(valid, pdf, 0.), dr.select(valid, g / dr.select(valid, gi, 1.), 0.)

    def sample(self, ctx, si, sample1, sample2, active=True):
        dist, delta, s, c, rough2, table_alpha2 = self._axes(si, active)
        wi, side, frame, active = self._sample_frame(si, s, c, active)
        m, _ = dist.sample(wi, sample2)
        m = dr.select(delta, mi.Vector3f(0, 0, 1), m)
        wo = mi.reflect(wi, m)
        pdf, factor = self._density(dist, wi, wo, m)
        enabled = dr.select(delta, mi.Bool(ctx.is_enabled(+mi.BSDFFlags.DeltaReflection)),
                            mi.Bool(ctx.is_enabled(+mi.BSDFFlags.GlossyReflection)))
        bs = mi.BSDFSample3f()
        bs.wo = self._sample_direction(si, s, c, side, frame, wo)
        geometric = dr.dot(si.n, si.to_world(bs.wo)) * side
        live = enabled & active & (wi.z > 0) & (delta | (pdf > 0))
        live &= (dr.squared_norm(si.n) == 0.) | (geometric > 0.)
        bs.pdf = dr.select(live, dr.select(delta, 1., pdf), 0.)
        bs.eta = mi.Float(1.)
        bs.sampled_type = dr.select(delta, mi.UInt32(+mi.BSDFFlags.DeltaReflection),
                                    mi.UInt32(+mi.BSDFFlags.GlossyReflection))
        bs.sampled_component = mi.UInt32(0)
        bs.sampled_roughness_squared = dr.select(delta, 0., rough2)
        color = self._color(si, dr.dot(wi, m), wi.z, table_alpha2, live)
        return bs, dr.select(live, color * dr.select(delta, 1., factor), mi.Spectrum(0.))

    def _eval(self, ctx, si, wo, active):
        dist, delta, s, c, _, table_alpha2 = self._axes(si, active)
        wi, wo, _, active = self._eval_frame(si, wo, s, c, active)
        h = wi + wo
        m = h * dr.rsqrt(dr.maximum(dr.squared_norm(h), 1e-30))
        pdf, factor = self._density(dist, wi, wo, m)
        live = (delta == mi.Bool(False)) & active & (pdf > 0.) & ctx.is_enabled(+mi.BSDFFlags.GlossyReflection)
        return dr.select(live, pdf, 0.), factor, dr.dot(wi, m), wi.z, table_alpha2, live

    def eval_pdf(self, ctx, si, wo, active=True):
        pdf, factor, mu, wi_cos, rough2, live = self._eval(ctx, si, wo, active)
        color = self._color(si, mu, wi_cos, rough2, live)
        return dr.select(live, color * (pdf * factor), mi.Spectrum(0.)), pdf

    def eval(self, ctx, si, wo, active=True):
        return self.eval_pdf(ctx, si, wo, active)[0]

    def pdf(self, ctx, si, wo, active=True):
        return self._eval(ctx, si, wo, active)[0]

    def to_string(self):
        return (f'BlenderReflection[fresnel={self.fresnel}, distribution={self.distribution}, '
                f'multiscatter={self.multiscatter}, inputs={self.inputs}]')


mi.register_bsdf('blender_glossy', lambda props: BlenderReflection(props, metallic=False))
mi.register_bsdf('blender_metallic', lambda props: BlenderReflection(props, metallic=True))
