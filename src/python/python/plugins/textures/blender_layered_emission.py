"""Radiance below a Cycles Principled coat and sheen, or OpenPBR fuzz."""

import drjit as dr
import mitsuba as mi

from ._base import TextureBase
from ...ad.bsdfs import cycles_ggx, cycles_layers, microfiber
from ...ad.bsdfs.common import is_active, spectral_color


class LayeredEmission(TextureBase):
    def __init__(self, props):
        super().__init__(props)
        if mi.is_polarized or not (mi.is_rgb or mi.is_spectral):
            raise ValueError('blender_layered_emission requires an unpolarized RGB or spectral variant.')
        self.radiance = props.get_emissive_texture('radiance')
        if mi.is_spectral and self.radiance.out_type() not in (
                mi.FieldValueType.Float, mi.FieldValueType.Spectrum):
            raise ValueError('Layered emission requires spectral radiance or an explicit '
                             'RGB radiance reconstruction field.')
        self.mesh_normal = (props.get_texture('mesh_normal')
                            if 'mesh_normal' in props else None)
        self.correct = props.get('bump_map_correction', True)
        self.openpbr_fuzz = props.get('openpbr_fuzz', False)
        self.sheen = is_active(props, 'sheen')
        self.coat = is_active(props, 'clearcoat')
        self.inputs = {}
        if 'coverage' in props:
            self.inputs['coverage'] = props.get_texture('coverage')
            if self.inputs['coverage'].out_type() != mi.FieldValueType.Float:
                raise ValueError('Layered emission coverage requires a scalar field.')
        if self.sheen:
            microfiber.prepare()
            self.inputs.update(sheen=props.get_unbounded_texture('sheen'),
                               sheen_roughness=props.get_texture('sheen_roughness', .5))
            if not self.openpbr_fuzz:
                self.inputs['sheen_tint'] = props.get_unbounded_texture('sheen_tint', 1.)
        if self.coat:
            if self.openpbr_fuzz:
                raise ValueError('Native OpenPBR coat attenuation of emission is unsupported.')
            ior = props.get('clearcoat_ior', 1.5)
            if mi.is_spectral and isinstance(ior, mi.Field) and ior.out_type() != mi.FieldValueType.Float:
                raise ValueError('Spectral layered emission requires a scalar clearcoat_ior.')
            cycles_ggx.prepare(schlick=True)
            self.inputs.update(
                clearcoat=props.get_unbounded_texture('clearcoat'),
                clearcoat_ior=props.get_unbounded_texture('clearcoat_ior', 1.5),
                clearcoat_tint=props.get_unbounded_texture('clearcoat_tint', 1.),
                clearcoat_roughness=props.get_texture('clearcoat_roughness', 0.))

    def out_type(self):
        return mi.FieldValueType.Spectrum if mi.is_spectral else mi.FieldValueType.Color3

    def out_dim(self):
        return dr.size_v(mi.UnpolarizedSpectrum) if mi.is_spectral else 3

    def traverse(self, callback):
        callback.put('radiance', self.radiance, mi.ParamFlags.Differentiable)
        if self.mesh_normal is not None:
            callback.put('mesh_normal', self.mesh_normal, mi.ParamFlags.NonDifferentiable)
        for name, value in self.inputs.items():
            callback.put(name, value, mi.ParamFlags.Differentiable)

    def _shading_query(self, si, active):
        # Area's light sampling uses the geometric frame. A direct hit
        # supplies the mesh's interpolated frame. Reconstruct the same
        # world-space shading normal for both strategies from the optional
        # per-corner attribute, or consistently use the geometric normal.
        view = si.to_world(si.wi)
        geom = mi.Vector3f(si.n)
        normal = geom
        if self.mesh_normal is not None:
            n = mi.Vector3f(self.mesh_normal.eval_3(si, active))
            n2 = dr.squared_norm(n)
            normal = dr.select(n2 > 1.e-20, n * dr.rsqrt(dr.maximum(n2, 1.e-20)), geom)
        query = mi.SurfaceInteraction3f(si)
        query.sh_frame = mi.Frame3f(normal)
        query.wi = query.to_local(view)
        return query, view

    def _apply_layers(self, result, query, view, active):
        geom = mi.Vector3f(query.n)
        sign = dr.dot(view, geom)
        normal = dr.mulsign(mi.Vector3f(query.sh_frame.n), sign)
        mu = dr.dot(view, normal)

        def scalar(key):
            return dr.maximum(self.inputs[key].eval_1(query, active), 0.)

        def color(key):
            return dr.maximum(spectral_color(self.inputs[key], query, active), 0.)

        if 'coverage' in self.inputs:
            # Evaluate the mask in the same interpolated frame on direct
            # hits, sampled points and reverse-direction MIS queries.
            result *= dr.minimum(1., scalar('coverage'))
        if self.sheen:
            coverage = scalar('sheen')
            energy = microfiber.lookup(mu, scalar('sheen_roughness'),
                                       openpbr=self.openpbr_fuzz)[2]
            if self.openpbr_fuzz:
                result *= 1. - dr.minimum(coverage, 1.) * energy
            else:
                result *= cycles_layers.sheen_transmission(coverage, color('sheen_tint'), energy)
        if self.coat:
            if self.correct:
                corrected = cycles_layers.valid_reflection_normal(
                    normal, dr.mulsign(geom, sign), view)
                mu = dr.dot(view, corrected)
            eta = dr.maximum(scalar('clearcoat_ior'), 1.)
            rough = dr.minimum(scalar('clearcoat_roughness'), 1.)
            reflectance = cycles_layers.coat_albedo(rough, mu, eta)
            result *= cycles_layers.coat_transmission(
                scalar('clearcoat'), color('clearcoat_tint'), eta, mu, reflectance)
        return dr.select(active, result, 0.)

    def eval_spec(self, si, active=True):
        query, view = self._shading_query(si, active)
        return self._apply_layers(self.radiance.eval(query, active), query, view, active)

    def eval_color3(self, si, active=True):
        if mi.is_spectral:
            raise ValueError('Spectral layered emission provides sampled radiance through eval().')
        return mi.Color3f(self.eval_spec(si, active))

    def eval_3(self, si, active=True):
        return self.eval_color3(si, active)

    def eval_1(self, si, active=True):
        value = self.eval_spec(si, active)
        return dr.mean(value) if mi.is_spectral else mi.luminance(value)

    def sample_spectrum(self, si, sample, active=True):
        if not mi.is_spectral:
            return si.wavelengths, self.eval_color3(si, active)
        query, view = self._shading_query(si, active)
        wavelengths, weight = self.radiance.sample_spectrum(query, sample, active)
        query.wavelengths = wavelengths
        return wavelengths, self._apply_layers(weight, query, view, active)

    def pdf_spectrum(self, si, active=True):
        query, _ = self._shading_query(si, active)
        return self.radiance.pdf_spectrum(query, active)

    def is_spatially_varying(self):
        return (self.mesh_normal is not None or self.radiance.is_spatially_varying() or
                any(value.is_spatially_varying() for value in self.inputs.values()))

    def to_string(self):
        return f'LayeredEmission[sheen={self.sheen}, coat={self.coat}]'


mi.register_field('blender_layered_emission', LayeredEmission)
