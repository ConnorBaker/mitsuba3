"""OpenPBR 1.1 surface inputs on the fork's RGB GGX and rough diffuse lobes.

This implementation covers surface reflection and zero-depth transmission.
The model uses the paired renderer's microfacet sampling, energy tables and
shading-frame corrections. It does not claim equivalence to a particular
reference renderer. Coating and fuzz require the explicit Cycles layer model.
See https://academysoftwarefoundation.github.io/OpenPBR/ for the equations.
"""

import math

import drjit as dr
import mitsuba as mi

from .blender_principled import BlenderPrincipledBSDF
from .common import is_active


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
_UNSUPPORTED = ('subsurface_weight', 'transmission_depth',
                'transmission_dispersion_scale', 'thin_film_weight',
                'coat_roughness_anisotropy', 'geometry_thin_walled',
                'emission_luminance')


def _validate(props):
    if not mi.is_rgb or mi.is_polarized:
        raise ValueError("open_pbr_surface requires a JIT RGB variant. "
                         "Spectral and polarization semantics are unsupported.")
    for key in _UNSUPPORTED:
        if key in props and is_active(props, key):
            raise ValueError(f"open_pbr_surface does not support active '{key}'.")
    layers = props.get('layer_model', 'openpbr')
    if layers not in ('openpbr', 'cycles'):
        raise ValueError("layer_model must be 'openpbr' or 'cycles'.")
    for key in ('coat_weight', 'fuzz_weight'):
        if is_active(props, key) and layers != 'cycles':
            raise ValueError(f"Active '{key}' requires layer_model='cycles' "
                             "to opt into Cycles' layer attenuation.")
    if 'coat_darkening' in props and props['coat_darkening'] != 1.0:
        raise ValueError("Custom coat_darkening is unsupported.")
    eta = props.get('specular_ior', 1.5)
    if not isinstance(eta, (int, float)) or not math.isfinite(eta) or eta <= 0:
        raise ValueError("specular_ior must be a finite positive constant.")
    if is_active(props, 'transmission_weight'):
        weight = props.get('specular_weight', 1.0)
        if eta == 1.0 or not isinstance(weight, (int, float)) or weight <= 0:
            raise ValueError("Refractive transmission requires non-unit IOR "
                             "and positive constant specular_weight.")
    return layers, eta


def modulated_ior(ior, weight):
    """OpenPBR dielectric weighting preserves the sign of the IOR contrast."""
    contrast = (ior - 1) / (ior + 1)
    epsilon = dr.clip(contrast * dr.safe_sqrt(weight), -0.99999, 0.99999)
    return (1 + epsilon) / (1 - epsilon)


def anisotropic_parameters(roughness, anisotropy):
    """Reparameterize the existing GGX sampler for OpenPBR's two NDF axes.

    The shared lobe applies its numerical floor and saturation to each axis.
    Clamping the ratio avoids an indeterminate 0/0 at maximum anisotropy.
    """
    ratio = dr.maximum(1 - anisotropy, 1e-5)
    alpha = dr.square(roughness) * dr.sqrt(2 / (1 + dr.square(ratio)))
    return dr.sqrt(alpha * dr.sqrt(ratio)), (1 - ratio) / 0.9


class OpenPBRSurface(BlenderPrincipledBSDF):
    """RGB surface subset with independent diffuse, metallic and glass colors."""

    def __init__(self, props):
        layers, eta = _validate(props)
        mapped = mi.Properties('open_pbr_surface')
        for name, (key, default) in _FIELDS.items():
            value = props.get(name, default)
            mapped[key] = float(value) if isinstance(value, int) else value
        for name, key in _MAPS.items():
            if name in props:
                mapped[key] = props[name]
        # OpenPBR uses the current paired GGX data. Keep the old estimator
        # available explicitly for comparisons against earlier scenes.
        mapped['cycles_tables'] = props.get('cycles_tables', True)
        if 'geometry_opacity' in props:
            mapped['alpha'] = props['geometry_opacity']
        mapped['eta'] = float(eta)
        mapped['two_sided'] = not is_active(mapped, 'transmission')
        super().__init__(mapped)
        self.layer_model = layers
        self.base_weight = props.get_texture('base_weight', 1.0)
        self.transmission_color = props.get_texture('transmission_color', 1.0)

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
        a.metal_tint = a.spec_tint
        a.dielectric_color = dr.clip(a.spec_tint, 0.0, 1.0)
        a.spec_tint = mi.UnpolarizedSpectrum(1.0)
        a.spec_eta = a.eta = modulated_ior(self.eta, weight)
        a.spec_ior_level = mi.Float(0.5)
        if self.has_transmission:
            a.transmission = dr.clip(a.transmission, 0.0, 1.0)
            a.glass_tint = dr.clip(self.transmission_color.eval(si, active), 0.0, 1.0)
            # OpenPBR 1.1, Dielectric base. An internal reflection cannot
            # receive the initial highlight tint. The incident direction
            # here still has its original sign, before two-sided evaluation.
            a.glass_reflection_color = dr.select(
                si.wi.z >= 0., a.dielectric_color, mi.UnpolarizedSpectrum(1.))
        if self.has_anisotropic:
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
        for name, key in _MAPS.items():
            if getattr(self, 'has_' + key):
                cb.put(name, getattr(self, key), differentiable)

    def parameters_changed(self, keys):
        aliases = {name: key for name, (key, _) in _FIELDS.items()}
        aliases.update(_MAPS)
        aliases.update(geometry_opacity='alpha', specular_ior='eta')
        super().parameters_changed([aliases.get(k, k) for k in keys])

    def to_string(self):
        return (f"OpenPBRSurface[layer_model={self.layer_model}, "
                f"base_color={self.base_color}, specular_ior={self.eta}]")


mi.register_bsdf('open_pbr_surface', lambda props: OpenPBRSurface(props))
