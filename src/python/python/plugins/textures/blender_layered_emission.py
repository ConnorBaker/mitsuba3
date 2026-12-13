"""Radiance below a Cycles Principled coat and sheen, or OpenPBR fuzz."""

import drjit as dr
import mitsuba as mi

from ._base import TextureBase
from ...ad.bsdfs import cycles_ggx, cycles_layers, microfiber
from ...ad.bsdfs.common import is_active


class LayeredEmission(TextureBase):
    def __init__(self, props):
        super().__init__(props)
        if not mi.is_rgb or mi.is_polarized:
            raise ValueError('blender_layered_emission requires an unpolarized RGB variant.')
        self.radiance = props.get_emissive_texture('radiance')
        self.mesh_normal = (props.get_texture('mesh_normal')
                            if 'mesh_normal' in props else None)
        self.correct = props.get('bump_map_correction', True)
        self.openpbr_fuzz = props.get('openpbr_fuzz', False)
        self.sheen = is_active(props, 'sheen')
        self.coat = is_active(props, 'clearcoat')
        self.inputs = {}
        if self.sheen:
            microfiber.prepare()
            self.inputs.update(sheen=props.get_unbounded_texture('sheen'),
                               sheen_roughness=props.get_texture('sheen_roughness', .5))
            if not self.openpbr_fuzz:
                self.inputs['sheen_tint'] = props.get_unbounded_texture('sheen_tint', 1.)
        if self.coat:
            if self.openpbr_fuzz:
                raise ValueError('Native OpenPBR coat attenuation of emission is unsupported.')
            cycles_ggx.prepare(schlick=True)
            self.inputs.update(
                clearcoat=props.get_unbounded_texture('clearcoat'),
                clearcoat_ior=props.get_unbounded_texture('clearcoat_ior', 1.5),
                clearcoat_tint=props.get_unbounded_texture('clearcoat_tint', 1.),
                clearcoat_roughness=props.get_texture('clearcoat_roughness', 0.))

    def traverse(self, callback):
        callback.put('radiance', self.radiance, mi.ParamFlags.Differentiable)
        if self.mesh_normal is not None:
            callback.put('mesh_normal', self.mesh_normal, mi.ParamFlags.NonDifferentiable)
        for name, value in self.inputs.items():
            callback.put(name, value, mi.ParamFlags.Differentiable)

    def eval_color3(self, si, active=True):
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
        sign = dr.dot(view, geom)
        normal = dr.mulsign(normal, sign)
        mu = dr.dot(view, normal)

        def scalar(key):
            return dr.maximum(self.inputs[key].eval_1(query, active), 0.)

        def color(key):
            return dr.maximum(self.inputs[key].eval(query, active), 0.)

        result = self.radiance.eval(query, active)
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

    def eval_3(self, si, active=True):
        return mi.Color3f(self.eval_color3(si, active))

    def eval_1(self, si, active=True):
        return mi.luminance(self.eval_3(si, active))

    def sample_spectrum(self, si, sample, active=True):
        return si.wavelengths, self.eval_color3(si, active)

    def is_spatially_varying(self):
        return (self.mesh_normal is not None or self.radiance.is_spatially_varying() or
                any(value.is_spatially_varying() for value in self.inputs.values()))

    def to_string(self):
        return f'LayeredEmission[sheen={self.sheen}, coat={self.coat}]'


mi.register_field('blender_layered_emission', LayeredEmission)
