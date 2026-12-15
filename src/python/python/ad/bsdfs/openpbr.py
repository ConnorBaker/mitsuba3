"""OpenPBR 1.1 surface inputs on the fork's GGX and rough diffuse lobes.

This implementation covers surface reflection and zero-depth transmission.
Unpolarized spectral variants use a sampled packet with nondispersive IOR.
The model uses the paired renderer's microfacet sampling, energy tables and
shading-frame corrections. It does not claim equivalence to a particular
reference renderer. Choose the published albedo-scaling approximation for
opaque coat and fuzz or the explicit Cycles model.
See https://academysoftwarefoundation.github.io/OpenPBR/ for the equations.
"""

import math

import drjit as dr
import mitsuba as mi

from . import cycles_ggx, openpbr_ggx
from .blender_principled import BlenderPrincipledBSDF
from .common import is_active, spectral_color
from .lobes import eta_to_r0, fresnel_dielectric


# Public name -> existing lobe input, default from MaterialX 1.39.4.
_FIELDS = {
    'base_color': ('base_color', 0.8),
    'base_diffuse_roughness': ('diffuse_roughness', 0.0),
    'base_metalness': ('metallic', 0.0),
    'specular_weight': ('spec_ior_level', 1.0),
    'specular_color': ('spec_tint', 1.0),
    'specular_roughness': ('roughness', 0.3),
    'specular_roughness_anisotropy': ('anisotropic', 0.0),
    'transmission_weight': ('transmission', 0.0),
    'coat_weight': ('clearcoat', 0.0),
    'coat_roughness': ('clearcoat_roughness', 0.0),
    'coat_ior': ('clearcoat_ior', 1.6),
    'coat_color': ('clearcoat_tint', 1.0),
    'fuzz_weight': ('sheen', 0.0),
    'fuzz_color': ('sheen_tint', 1.0),
    'fuzz_roughness': ('sheen_roughness', 0.5),
}

_MAPS = {
    'geometry_normalmap': 'normalmap',
    'geometry_coat_normalmap': 'clearcoat_normalmap',
}

# These parameters activate lobes outside the surface model. A field could
# vary over the mesh, so only a literal zero is a provably inactive input.
_UNSUPPORTED = ('transmission_depth',
                'transmission_dispersion_scale', 'thin_film_weight',
                'emission_luminance')


def _validate(props):
    if mi.is_polarized or not (mi.is_rgb or mi.is_spectral):
        raise ValueError("open_pbr_surface requires an unpolarized RGB or spectral variant.")
    for key in _UNSUPPORTED:
        if key in props and is_active(props, key):
            raise ValueError(f"open_pbr_surface does not support active '{key}'.")
    layers = props.get('layer_model', 'openpbr')
    if layers not in ('openpbr', 'openpbr_coat', 'cycles'):
        raise ValueError("layer_model must be 'openpbr', 'openpbr_coat' or 'cycles'.")
    coat, fuzz = is_active(props, 'coat_weight'), is_active(props, 'fuzz_weight')
    thin = props.get('geometry_thin_walled', False)
    if not isinstance(thin, bool):
        raise ValueError('geometry_thin_walled must be a constant boolean.')
    if thin:
        if is_active(props, 'transmission_weight') or coat or fuzz:
            raise ValueError('geometry_thin_walled currently requires uncoated sheets '
                             'without fuzz or glass transmission.')
        if not props.get('cycles_tables', True):
            raise ValueError('geometry_thin_walled requires the paired GGX tables.')
    elif is_active(props, 'subsurface_weight'):
        raise ValueError('Bulk subsurface_weight needs the MaterialX interior adapter.')
    if layers == 'openpbr' and (coat or fuzz):
        key = 'coat_weight' if coat else 'fuzz_weight'
        raise ValueError(f"Active '{key}' requires an explicit layer model.")
    if layers == 'openpbr_coat':
        if (coat or fuzz) and is_active(props, 'transmission_weight'):
            raise ValueError("openpbr_coat requires an opaque substrate.")
        if not props.get('cycles_tables', True):
            raise ValueError("openpbr_coat requires the paired GGX tables.")
        ior = props.get('coat_ior', 1.6)
        if not isinstance(ior, (int, float)) or not math.isfinite(ior) or ior < 1.:
            raise ValueError("openpbr_coat requires a constant coat_ior >= 1.")
    else:
        if is_active(props, 'coat_roughness_anisotropy'):
            raise ValueError("coat_roughness_anisotropy requires layer_model='openpbr_coat'.")
        if 'coat_darkening' in props and props['coat_darkening'] != 1.0:
            raise ValueError("Custom coat_darkening requires layer_model='openpbr_coat'.")
    eta = props.get('specular_ior', 1.5)
    paired = props.get('cycles_tables', True)
    if isinstance(eta, (int, float)):
        if not math.isfinite(eta) or eta <= 0.:
            raise ValueError("specular_ior must be finite and positive.")
        eta = float(eta)
    elif not paired or not isinstance(eta, mi.Field):
        raise ValueError("A spatial specular_ior requires a Field and cycles_tables=True.")
    if mi.is_spectral:
        for key, value in (('specular_ior', eta), ('coat_ior', props.get('coat_ior', 1.6))):
            if isinstance(value, mi.Field) and value.out_type() != mi.FieldValueType.Float:
                raise ValueError(f"Spectral open_pbr_surface requires a scalar '{key}'. "
                                 "Wavelength-dependent indices are unsupported.")
    if not paired and is_active(props, 'transmission_weight'):
        weight = props.get('specular_weight', 1.0)
        if eta == 1.0 or not isinstance(weight, (int, float)) or weight <= 0:
            raise ValueError("With cycles_tables=False transmission requires non-unit IOR "
                             "and positive constant specular_weight.")
    return layers, eta


def modulated_ior(ior, weight):
    """OpenPBR dielectric weighting preserves the sign of the IOR contrast."""
    contrast = (ior - 1) / (ior + 1)
    epsilon = dr.clip(contrast * dr.safe_sqrt(weight), -0.99999, 0.99999)
    return (1 + epsilon) / (1 - epsilon)


def anisotropic_parameters(roughness, anisotropy):
    """Compatibility mapping for the original cycles_tables=False sampler.

    The shared lobe applies its numerical floor and saturation to each axis.
    Clamping the ratio avoids an indeterminate 0/0 at maximum anisotropy.
    """
    ratio = dr.maximum(1 - anisotropy, 1e-5)
    alpha = dr.square(roughness) * dr.sqrt(2 / (1 + dr.square(ratio)))
    return dr.sqrt(alpha * dr.sqrt(ratio)), (1 - ratio) / 0.9


def anisotropic_axes(roughness, anisotropy):
    """OpenPBR 1.1 microfacet widths along the tangent and bitangent.

    The tangent width may exceed one. Keep the narrow axis at the
    distribution's numerical floor when the other axis is broad, so a
    line highlight at full anisotropy cannot collapse to a delta mirror.
    Both widths still vanish on a perfectly smooth surface.
    """
    ratio = 1. - anisotropy
    tangent = dr.square(roughness) * dr.sqrt(2. / (1. + dr.square(ratio)))
    bitangent = dr.maximum(ratio * tangent, dr.minimum(tangent, 1e-4))
    return tangent, bitangent


def coated_base_parameters(ior, roughness, coat_ior, coat_roughness, coverage):
    """OpenPBR 1.1, Coat, Roughening and Total internal reflection.

    Blend IOR ratios, inverting the coat-base ratio if the coat is denser.
    This avoids spurious internal reflection when using external directions.
    Accumulate slope variance for the two passes through the coat.
    """
    ratio = dr.maximum(ior / coat_ior, coat_ior / ior)
    combined = dr.square(dr.square(roughness)) + 2 * dr.square(dr.square(coat_roughness))
    coated = dr.safe_sqrt(dr.safe_sqrt(dr.minimum(1., combined)))
    return dr.lerp(ior, ratio, coverage), dr.lerp(roughness, coated, coverage)


def coat_scaling(a, cos_i, cos_o):
    """Published albedo scaling, darkening and two-way absorption.

    Use normal-incidence reflectance for the opaque base albedo estimate,
    Mitsuba's hemispherical dielectric fit for the rough internal return,
    and the exact directional Fresnel for its smooth limit.
    """
    eta = a.clearcoat_ior
    mu_i = dr.clip(cos_i, 0., 1.)
    mu_o = dr.clip(cos_o, 0., 1.)
    smooth = fresnel_dielectric(mu_i, eta)
    rough = 1. - (1. - mi.fresnel_diffuse_reflectance(eta)) / dr.square(eta)
    k = dr.select(eta == 1., 0., dr.lerp(smooth, rough, a.coat_base_roughness))
    darkening = (1. - k) / dr.maximum(1. - k * a.coat_base_albedo, 1e-7)
    darkening = dr.select(a.coat_base_albedo >= 1., 1., darkening)

    def path(mu):
        cosine_sq = 1. - (1. - dr.square(mu)) / dr.square(eta)
        return dr.rsqrt(dr.maximum(cosine_sq, 1e-12))

    # coat_color is the normal-incidence transmittance of BOTH passes.
    tint = dr.power(a.clearcoat_tint, .5 * (path(mu_i) + path(mu_o)))
    transmission = dr.lerp(1., tint * (1. - a.coat_albedo), a.clearcoat)
    return transmission * dr.lerp(1., darkening, a.clearcoat * a.coat_darkening)


class OpenPBRSurface(BlenderPrincipledBSDF):
    """Surface subset with independent diffuse, metallic and glass colors."""

    supports_spatial_indices = True

    def __init__(self, props):
        layers, eta = _validate(props)
        mapped = mi.Properties('open_pbr_surface')
        for name, (key, default) in _FIELDS.items():
            value = props.get(name, default)
            mapped[key] = float(value) if isinstance(value, int) else value
        for name, key in _MAPS.items():
            if name in props:
                mapped[key] = props[name]
        if props.get('geometry_thin_walled', False):
            mapped['thin_subsurface'] = props.get('subsurface_weight', 0.)
            if is_active(mapped, 'thin_subsurface'):
                mapped['thin_subsurface_color'] = props.get('subsurface_color', .8)
                mapped['thin_subsurface_anisotropy'] = props.get(
                    'subsurface_scatter_anisotropy', 0.)
        # OpenPBR uses the current paired GGX data. Keep the old estimator
        # available explicitly for comparisons against earlier scenes.
        mapped['cycles_tables'] = props.get('cycles_tables', True)
        if 'geometry_opacity' in props:
            mapped['alpha'] = props['geometry_opacity']
        mapped['eta'] = eta
        mapped['two_sided'] = not is_active(mapped, 'transmission')
        super().__init__(mapped)
        self.layer_model = layers
        self.base_weight = props.get_texture('base_weight', 1.0)
        self.transmission_color = props.get_texture('transmission_color', 1.0)
        if layers == 'openpbr_coat':
            self.openpbr_coat = self.has_clearcoat
            self.openpbr_fuzz = self.has_sheen
            self.coat_darkening = props.get_texture('coat_darkening', 1.)
            self.clearcoat_anisotropic = props.get_texture('coat_roughness_anisotropy', 0.)
            self.has_clearcoat_anisotropic = is_active(props, 'coat_roughness_anisotropy')
            if self.has_clearcoat_anisotropic:
                self._initialize_lobes()
        self._prepare_ggx()

    def _prepare_ggx(self):
        if self.cycles_tables and (self.has_anisotropic or self.has_clearcoat_anisotropic):
            self._anisotropic_tables = openpbr_ggx.prepare()

    def _reflection_compensation(self, attr, wi, fresnel_avg):
        if attr.specular_axes is not None:
            return openpbr_ggx.reflection(attr.specular_axes, wi, fresnel_avg)
        return super()._reflection_compensation(attr, wi, fresnel_avg)

    @staticmethod
    def _coat_albedo(a, wi, fresnel):
        # The paired clearcoat closure uses single-scattering GGX.
        if a.coat_axes is not None:
            energy = openpbr_ggx.reflection_energy(a.coat_axes, wi)
        else:
            energy = cycles_ggx.reflection_energy(a.coat_table_roughness, wi.z)
        return dr.select(a.clearcoat_ior == 1., 0., dr.clip(energy * fresnel, 0., 1.))

    @staticmethod
    def _coat_underlayer(a, weights, cos_i, cos_o, sampling=False):
        scale = coat_scaling(a, cos_i, cos_o)
        if sampling:
            scale = dr.mean(scale)
        for key in ('metallic', 'specular', 'diffuse'):
            weights[key] *= scale

    def fetch_attributes(self, si, active):
        a = super().fetch_attributes(si, active)
        # The base weight scales diffuse reflection and the conductor F0.
        # Metalness still controls the mixture independently.
        a.diffuse = dr.clip(self.base_weight.eval_1(si, active), 0.0, 1.0)
        a.base_color = dr.clip(a.base_color, 0.0, 1.0)
        a.metal_color = a.diffuse * a.base_color
        a.metallic = dr.clip(a.metallic, 0.0, 1.0)
        weight = dr.maximum(a.spec_ior_level, 0.0)
        a.metal_scale = dr.minimum(weight, 1.0)
        a.dielectric_color = dr.clip(a.spec_tint, 0.0, 1.0)
        a.metal_tint = a.dielectric_color
        a.spec_tint = mi.UnpolarizedSpectrum(1.0)
        # The shared shader has already evaluated the index at this hit.
        # Both reflection and refraction use the same modulated contrast.
        ior = a.eta if self.has_eta_field else self.eta
        if self.openpbr_fuzz:
            a.sheen = dr.clip(a.sheen, 0., 1.)
            a.sheen_tint = dr.clip(a.sheen_tint, 0., 1.)
        if self.openpbr_coat:
            a.clearcoat = dr.clip(a.clearcoat, 0., 1.)
            a.clearcoat_tint = dr.clip(a.clearcoat_tint, 0., 1.)
            a.coat_darkening = dr.clip(self.coat_darkening.eval_1(si, active), 0., 1.)
            ior, a.roughness = coated_base_parameters(
                ior, a.roughness, a.clearcoat_ior, a.clearcoat_roughness, a.clearcoat)
            if self.has_clearcoat_anisotropic:
                angle = dr.clip(self.clearcoat_anisotropic.eval_1(si, active), 0., 1.)
                a.coat_axes = anisotropic_axes(a.clearcoat_roughness, angle)
        a.spec_eta = a.eta = modulated_ior(ior, weight)
        a.spec_ior_level = mi.Float(0.5)
        if self.openpbr_coat:
            f0 = eta_to_r0(a.eta)
            dielectric = dr.lerp(a.metal_color, a.dielectric_color, f0)
            a.coat_base_albedo = dr.lerp(
                dielectric, a.metal_color * a.metal_scale, a.metallic)
            a.coat_base_roughness = dr.lerp(1., a.roughness, dr.lerp(f0, 1., a.metallic))
        if self.has_transmission:
            a.transmission = dr.clip(a.transmission, 0.0, 1.0)
            a.glass_tint = dr.clip(spectral_color(self.transmission_color, si, active), 0.0, 1.0)
            # OpenPBR 1.1, Dielectric base. An internal reflection cannot
            # receive the initial highlight tint. The incident direction
            # here still has its original sign, before two-sided evaluation.
            a.glass_reflection_color = dr.select(
                si.wi.z >= 0., a.dielectric_color, mi.UnpolarizedSpectrum(1.))
        if self.has_anisotropic and self.cycles_tables:
            a.specular_axes = anisotropic_axes(a.roughness, a.anisotropic)
        elif self.has_anisotropic:
            a.roughness, a.anisotropic = anisotropic_parameters(
                dr.clip(a.roughness, 0.0, 1.0), dr.clip(a.anisotropic, 0.0, 1.0))
        return a

    def traverse(self, cb):
        differentiable = mi.ParamFlags.Differentiable
        for name, (key, _) in _FIELDS.items():
            flags = differentiable
            if name == 'specular_roughness':
                flags |= mi.ParamFlags.Discontinuous
            cb.put(name, getattr(self, key), flags)
        cb.put('base_weight', self.base_weight, differentiable)
        cb.put('specular_ior', self.eta, differentiable | mi.ParamFlags.Discontinuous)
        cb.put('geometry_opacity', self.alpha, differentiable)
        cb.put('transmission_color', self.transmission_color, differentiable)
        if self.has_thin_subsurface:
            cb.put('subsurface_weight', self.thin_subsurface, differentiable)
            cb.put('subsurface_color', self.thin_subsurface_color, differentiable)
            cb.put('subsurface_scatter_anisotropy', self.thin_subsurface_anisotropy,
                   differentiable)
        if self.layer_model == 'openpbr_coat':
            cb.put('coat_darkening', self.coat_darkening, differentiable)
            cb.put('coat_roughness_anisotropy', self.clearcoat_anisotropic, differentiable)
        for name, key in _MAPS.items():
            if getattr(self, 'has_' + key):
                cb.put(name, getattr(self, key), differentiable)

    def parameters_changed(self, keys):
        aliases = {name: key for name, (key, _) in _FIELDS.items()}
        aliases.update(_MAPS)
        aliases.update(geometry_opacity='alpha', specular_ior='eta')
        aliases['coat_roughness_anisotropy'] = 'clearcoat_anisotropic'
        super().parameters_changed([aliases.get(k, k) for k in keys])
        self.openpbr_coat = self.layer_model == 'openpbr_coat' and self.has_clearcoat
        self.openpbr_fuzz = self.layer_model == 'openpbr_coat' and self.has_sheen
        self._prepare_ggx()

    def to_string(self):
        return (f"OpenPBRSurface[layer_model={self.layer_model}, "
                f"base_color={self.base_color}, specular_ior={self.eta}]")


mi.register_bsdf('open_pbr_surface', lambda props: OpenPBRSurface(props))
