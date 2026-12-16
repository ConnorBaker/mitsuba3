# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# This code is derived from Blender Cycles and was developed at Meta.

from __future__ import annotations  # Delayed parsing of type annotations

from typing import Tuple

import drjit as dr
import mitsuba as mi

from .common import *
from . import cycles_ggx, cycles_layers, cycles_thin_film, microfiber
from .lobes import *


class dotdict(dict):
    """
    dot.notation access to dictionary attributes
    """

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class BlenderPrincipledBSDF(mi.BSDF):
    """
    Principled BSDF with a Blender 4.5 profile and optional Cycles 5.3.1 tables.

    Parameters:
        - base_color (Texture): The base color texture
        - roughness (Texture): The roughness texture
        - anisotropic (Texture): The anisotropic texture
        - anisotropic_rot (Texture): The anisotropic rotation texture in [0, 1]
        - eta (float or Field): Main index of refraction. Spatial inputs
          require cycles_tables=True.
        - transmission (Texture): The specular transmission texture
        - sheen (Texture): The sheen texture
        - sheen_tint (Texture): The sheen tint texture
        - sheen_roughness (Texture): The sheen roughness texture
        - thin_subsurface (Texture): Thin-wall diffuse scattering weight
        - thin_subsurface_anisotropy (Texture): Forward/backward scattering bias
        - thin_film_thickness (Texture): Cycles dielectric film thickness in nm
        - thin_film_ior (Texture): Absolute film index of refraction
        - thin_film_xyz_to_rgb (str): Nine comma-separated XYZ D65 matrix entries, row major
        - spec_ior_level (Texture): The specular IOR level texture to adjust specularity. 0.0 removes all reflections, 1.0 doubles the reflections.
        - spec_tint (Texture): The specular tint texture
        - metallic (Texture): The metallic texture
        - clearcoat (Texture): The clearcoat texture
        - clearcoat_roughness (Texture): The clearcoat gloss texture
        - clearcoat_ior (Texture): The clearcoat IOR texture
        - clearcoat_tint (Texture): The clearcoat tint texture
        - clearcoat_normalmap (Texture): Clearcoat normalmap texture (default: null)
        - normalmap (Texture): Base layer normal map (default: null)
        - bump_reference (Field): Cycles automatic displacement bump, encoded in
          the mesh tangent frame. Sets the shading normal before closure inputs.
        - alpha (Texture): Opacity texture (default: 1.0)
        - cycles_tables (bool): Use the Blender 5.3.1 GGX energy and albedo
          tables, correlated masking and closure-first glass sampling.
          The paired profile treats filtered microfacet widths whose product
          is at most 2e-10 as discrete reflection and refraction events.
    """

    supports_cycles_tables = True
    supports_ior_fields = True
    supports_bump_reference = True
    supports_thin_subsurface = True
    supports_dielectric_film = True
    openpbr_coat = False
    openpbr_fuzz = False
    has_clearcoat_anisotropic = False

    def __init__(self, props):
        mi.BSDF.__init__(self, props)

        # Parameter definitions
        self.two_sided = props.get("two_sided", False)
        # HSR: Blender's Principled `distribution` enum (GGX / MULTI_GGX), which this
        # plugin previously had no notion of -- it implemented MULTI_GGX unconditionally.
        # Measured on a one-material furnace sphere against Cycles (constant white world,
        # saturated base, mean over the frame), mi/cy at a material that says GGX:
        #
        #     dielectric r=0.5  1.0018      metal r=0.5  1.0126      glass r=0.5  1.0179
        #     dielectric r=0.9  1.0052      metal r=0.9  1.0433      glass r=0.9  1.0969
        #
        # -- i.e. up to +9.7% too bright, always in the same direction, because the
        # multiple-scattering energy Cycles only adds under MULTI_GGX was being added
        # always. The same table at MULTI_GGX is 0.9927..1.0180, which is what this plugin
        # already reproduced and still must.
        #
        # Default True because Cycles' own default is MULTI_GGX: `PrincipledBsdfNode`'s
        # constructor sets `distribution = CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID`.
        self.multiscatter = props.get("multiscatter", True)
        self.cycles_tables = bool(props.get("cycles_tables", False))
        self.owner_local_skin_layer = props.get("owner_local_skin_layer", False)
        # Cycles accepts HDR inputs. Its closure-specific bounds are
        # applied at the shading point, after interpolation and math.
        color = props.get_unbounded_texture if self.cycles_tables else props.get_texture
        self.base_color = color("base_color", 0.5)
        self.diffuse_roughness = props.get_texture("diffuse_roughness", 0.0)
        self.roughness = props.get_texture("roughness", 0.5)
        self.has_specular = True
        self.spec_ior_level = props.get_texture("spec_ior_level", 0.5)
        self.has_anisotropic = is_active(props, "anisotropic")
        self.anisotropic = props.get_texture("anisotropic", 0.0)
        self.anisotropic_rot = props.get_texture("anisotropic_rot", 0.0)
        self.has_transmission = is_active(props, "transmission")
        self.transmission = props.get_texture("transmission", 0.0)
        self.has_thin_subsurface = is_active(props, "thin_subsurface")
        if self.has_thin_subsurface:
            if not self.cycles_tables or self.has_transmission:
                raise ValueError('thin_subsurface requires cycles_tables and no bulk transmission.')
            self.thin_subsurface = props.get_texture('thin_subsurface')
            self.thin_subsurface_anisotropy = props.get_unbounded_texture(
                'thin_subsurface_anisotropy', 0.)
            self.thin_subsurface_color = (
                color('thin_subsurface_color') if 'thin_subsurface_color' in props else None)
        self.has_sheen = is_active(props, "sheen")
        self.sheen = props.get_texture("sheen", 0.0)
        # Explicit black is a valid tint, including literal scalar zero.
        self.has_sheen_tint = "sheen_tint" in props
        # HSR: Blender's `Sheen Tint` default is WHITE, and the neutral value of a TINT is 1,
        # not 0. Defaulting it to 0 makes an absent property delete the lobe the caller just
        # asked for by setting `sheen` -- a silent fallback, and the same trap `spec_tint`
        # carries. The exporter always emits this property, so nothing that round-trips
        # through Blender is affected; what is affected is a hand-written dict.
        self.sheen_tint = color("sheen_tint", 1.0)
        self.sheen_roughness = props.get_texture("sheen_roughness", 0.5)
        self.has_spec_tint = self.cycles_tables or is_active(props, "spec_tint")
        self.spec_tint = color("spec_tint", 1.0 if self.cycles_tables else 0.0)
        self.has_metallic = is_active(props, "metallic")
        self.metallic = props.get_texture("metallic", 0.0)
        self.has_thin_film = "thin_film_thickness" in props
        if self.has_thin_film:
            if (not self.cycles_tables or not mi.is_rgb or mi.is_polarized or
                    self.has_metallic or self.has_transmission or self.has_thin_subsurface):
                raise ValueError('Thin film requires a Cycles RGB opaque dielectric.')
            self.film_thickness = props.get_unbounded_texture('thin_film_thickness')
            self.film_ior = props.get_unbounded_texture('thin_film_ior', 1.33)
            self.film_table = cycles_thin_film.prepare(props)

        self.has_clearcoat = is_active(props, "clearcoat")
        self.clearcoat = props.get_texture("clearcoat", 0.0)
        self.clearcoat_roughness = props.get_texture("clearcoat_roughness", 0.0)
        self.clearcoat_ior = props.get_texture("clearcoat_ior", 1.5)
        self.clearcoat_tint = color("clearcoat_tint", 1.0)
        self.has_clearcoat_normalmap = is_active(props, "clearcoat_normalmap")
        self.clearcoat_normalmap = props.get_texture("clearcoat_normalmap", 0.0)

        assert not (
            self.has_transmission and self.two_sided
        ), "Only materials without a specular transmission lobe can be two sided."

        # Cycles' per-material "Bump Map Correction"
        # (`SOCKET_BOOLEAN(use_bump_map_correction, ..., true)` in `scene/shader.cpp`),
        # defaulted ON exactly as Blender defaults it. See `_bump_shadowing`.
        self.bump_map_correction = bool(props.get("bump_map_correction", True))
        self.has_normalmap = is_active(props, "normalmap")
        self.normalmap = props.get_texture("normalmap", 0.0)
        self.bump_reference = (props.get_texture("bump_reference")
                               if "bump_reference" in props else None)

        # Alpha zero is a fully active null lobe. is_active() tests
        # scattering weights, whose zero has exactly the opposite meaning.
        self.has_alpha = "alpha" in props
        self.alpha = props.get_texture("alpha", 1.0)

        # Eta and specular has one to one correspondence, both of them can not be specified.
        assert not ("eta" in props.keys() and "specular" in props.keys())

        eta = props.get("eta", 1.5)
        self.has_eta_field = not isinstance(eta, (int, float))
        if self.has_eta_field:
            if not self.cycles_tables:
                raise ValueError("A spatial eta requires cycles_tables=True.")
            self.eta = props.get_unbounded_texture("eta")
        else:
            if not self.cycles_tables and self.has_transmission and eta == 1.0:
                eta = 1.001
            self.eta = mi.Float(eta)

        self._initialize_lobes()

        # Keep references to the shared lookup data on the BSDF. A frozen
        # render traverses instance attributes, while module caches are hidden.
        if self.cycles_tables:
            self._ggx_tables = cycles_ggx.prepare(glass=self.has_transmission, schlick=True)
        else:
            names = ["ggx_gen_schlick_ior_s"]
            if self.multiscatter:
                names.extend(("ggx_E", "ggx_Eavg"))
                if self.has_transmission:
                    names.extend(("ggx_glass_E", "ggx_glass_inv_E"))
            self._ggx_tables = tuple(fetch_table(name) for name in names)
        if self.has_sheen:
            self._sheen_coefficients = microfiber.prepare()

    def traverse(self, cb):
        F = mi.ParamFlags
        cb.put("base_color", self.base_color, F.Differentiable)
        cb.put("metallic", self.metallic, F.Differentiable)
        cb.put("clearcoat", self.clearcoat, F.Differentiable)
        cb.put("diffuse_roughness", self.diffuse_roughness, F.Differentiable)
        cb.put("clearcoat_roughness", self.clearcoat_roughness, F.Differentiable)
        cb.put("clearcoat_ior", self.clearcoat_ior, F.Differentiable)
        cb.put("clearcoat_tint", self.clearcoat_tint, F.Differentiable)
        cb.put("roughness", self.roughness, F.Differentiable | F.Discontinuous)
        cb.put("anisotropic", self.anisotropic, F.Differentiable)
        cb.put("anisotropic_rot", self.anisotropic_rot, F.Differentiable)
        cb.put("spec_tint", self.spec_tint, F.Differentiable)
        cb.put("spec_ior_level", self.spec_ior_level, F.Differentiable)
        cb.put("sheen", self.sheen, F.Differentiable)
        cb.put("sheen_tint", self.sheen_tint, F.Differentiable)
        cb.put("sheen_roughness", self.sheen_roughness, F.Differentiable)
        cb.put("transmission", self.transmission, F.Differentiable)
        if self.has_thin_film:
            cb.put('thin_film_thickness', self.film_thickness, F.Differentiable)
            cb.put('thin_film_ior', self.film_ior, F.Differentiable)
        if self.has_thin_subsurface:
            cb.put('thin_subsurface', self.thin_subsurface, F.Differentiable)
            cb.put('thin_subsurface_anisotropy', self.thin_subsurface_anisotropy,
                   F.Differentiable)
            if self.thin_subsurface_color is not None:
                cb.put('thin_subsurface_color', self.thin_subsurface_color, F.Differentiable)
        cb.put("normalmap", self.normalmap, F.Differentiable)
        if self.bump_reference is not None:
            cb.put("bump_reference", self.bump_reference, F.Differentiable)
        cb.put("eta", self.eta, F.Differentiable | F.Discontinuous)
        cb.put("alpha", self.alpha, F.Differentiable)

    def parameters_changed(self, keys):
        if self.has_thin_film and any(k in keys for k in ('metallic', 'transmission')):
            raise ValueError('Thin film requires a Cycles RGB opaque dielectric.')
        # Update the self.has_* attributes based on keys
        for k in keys:
            name = f"has_{k}"
            if hasattr(self, name):
                setattr(self, name, True)

        if not self.cycles_tables and "eta" in keys:
            self.eta[self.eta == 1.0] = 1.001

        self._initialize_lobes()

    def _initialize_lobes(self):
        F = mi.BSDFFlags

        self.components_mapping = dotdict()
        components = []

        # A varying roughness or the per-ray glossy filter can change the
        # measure at each hit. Advertise both possibilities on the component.
        reflect, transmit = F.GlossyReflection, F.GlossyTransmission
        if self.cycles_tables:
            reflect = reflect | F.DeltaReflection
            transmit = transmit | F.DeltaTransmission

        # Diffuse reflection lobe
        components.append(F.DiffuseReflection | F.FrontSide)
        self.components_mapping.diffuse = len(components) - 1
        if self.has_thin_subsurface:
            components.append(F.DiffuseTransmission | F.FrontSide | F.BackSide)
            self.components_mapping.thin_transmit = len(components) - 1

        # Clearcoat lobe
        if self.has_clearcoat:
            coat = reflect | F.FrontSide
            if self.has_clearcoat_anisotropic:
                coat |= F.Anisotropic
            components.append(coat)
            self.components_mapping.clearcoat = len(components) - 1

        # Specular transmission lobe
        if self.has_transmission:
            f = (
                reflect
                | transmit
                | F.FrontSide
                | F.BackSide
                | F.NonSymmetric
            )
            if self.has_anisotropic:
                f = f | F.Anisotropic
            components.append(f)
            self.components_mapping.trans_reflect = len(components) - 1
            self.components_mapping.trans_refract = len(components) - 1

        # Main specular reflection lobe
        if self.has_specular:
            f = reflect | F.FrontSide | F.BackSide
            if self.has_anisotropic:
                f = f | F.Anisotropic
            components.append(f)
            self.components_mapping.specular = len(components) - 1

        # A transmissive material is double-sided in Cycles even though it cannot be
        # wrapped in `twosided` here: `shader_setup_from_ray` flips `sd->N`/`sd->Ng` on
        # EVERY backfacing hit, so all of its closures shade on interior hits too. The
        # impls reproduce that with the unconditional mirror; the flags must agree.
        if self.two_sided or self.has_transmission or self.has_thin_subsurface:
            for i in range(len(components)):
                components[i] |= F.FrontSide | F.BackSide

        # Packed meshes only construct their UV-aligned tangent frame for
        # BSDFs that request it. Decoding a map in the arbitrary orthonormal
        # fallback basis rotates the perturbation and erases UV handedness.
        for i in range(len(components)):
            is_coat = self.has_clearcoat and i == self.components_mapping.clearcoat
            if self.bump_reference is not None or (
                    self.has_clearcoat_normalmap if is_coat else self.has_normalmap):
                components[i] |= F.NormalMapped

        if self.has_alpha:
            f = F.Null | F.FrontSide | F.BackSide
            components.append(f)
            self.components_mapping.null = len(components) - 1

        flags = 0
        for c in components:
            flags |= c

        self.m_components = components
        self.m_flags = flags

        if not self.has_eta_field:
            dr.make_opaque(self.eta)

    def fetch_attributes(
        self, si: mi.SurfaceInteraction3f, active: mi.Bool
    ) -> dotdict:
        """
        Fetch BSDF attributes for the current surface interaction
        """
        attr = dotdict()
        # Cycles' "filter glossy" floor for this shade point, set by the integrator.
        # Zero on any interaction the integrator did not touch, which makes every lobe
        # below identical to what it was.
        attr.min_alpha = si.min_alpha
        attr.specular_axes = attr.coat_axes = None
        attr.thin_film = None
        if self.has_thin_film:
            attr.thin_film = (self.film_thickness.eval_1(si, active),
                              self.film_ior.eval_1(si, active), self.film_table)
        attr.diffuse_roughness = self.diffuse_roughness.eval_1(si, active)
        attr.diffuse = 1.0
        attr.base_color = spectral_color(self.base_color, si, active)
        # The Blender profile ties glass tint and metallic reflectance
        # to base_color. OpenPBR exposes independent inputs.
        if self.cycles_tables:
            # Blender 5.3.1 kernel/svm/closure.h. Only the conductor F0
            # and glass tint share an upper bound. Diffuse can exceed one.
            attr.base_color = dr.maximum(attr.base_color, 0.)
            attr.metal_color = dr.minimum(attr.base_color, 1.)
        else:
            attr.metal_color = attr.base_color
        if self.has_thin_subsurface:
            # Cycles uses clamped Base Color. OpenPBR supplies a separate
            # subsurface color, independent of base_weight and base_color.
            attr.thin_color = (attr.metal_color if self.thin_subsurface_color is None else
                               dr.clip(spectral_color(self.thin_subsurface_color, si, active), 0., 1.))
            attr.thin_weight = dr.clip(self.thin_subsurface.eval_1(si, active), 0., 1.)
            g = self.thin_subsurface_anisotropy.eval_1(si, active)
            attr.thin_forward = dr.clip(.5 * (1. + g), 0., 1.)
        attr.metal_scale = 1.0
        attr.glass_tint = dr.sqrt(dr.maximum(attr.metal_color, 0.0)) if self.has_transmission else None
        attr.sheen = self.sheen.eval_1(si, active) if self.has_sheen else mi.Float(0.0)
        attr.sheen_tint = (
            spectral_color(self.sheen_tint, si, active)
            if self.has_sheen_tint
            else mi.UnpolarizedSpectrum(1.0)  # HSR: neutral tint is 1; see __init__
        )
        attr.sheen_roughness = (
            self.sheen_roughness.eval_1(si, active) if self.has_sheen else mi.Float(0.0)
        )
        attr.anisotropic = (
            self.anisotropic.eval_1(si, active)
            if self.has_anisotropic
            else mi.Float(0.0)
        )
        attr.anisotropic_rot = (
            self.anisotropic_rot.eval_1(si, active)
            if self.has_anisotropic
            else mi.Float(0.0)
        )
        attr.roughness = self.roughness.eval_1(si, active)
        attr.transmission = (
            self.transmission.eval_1(si, active)
            if self.has_transmission
            else mi.Float(0.0)
        )
        attr.spec_tint = (
            spectral_color(self.spec_tint, si, active)
            if self.has_spec_tint
            else mi.UnpolarizedSpectrum(0.0)
        )
        attr.spec_ior_level = self.spec_ior_level.eval_1(si, active)
        if self.cycles_tables:
            attr.spec_tint = dr.maximum(attr.spec_tint, 0.)
            attr.metal_tint = dr.minimum(attr.spec_tint, 1.)
        else:
            attr.metal_tint = attr.spec_tint if self.has_spec_tint else None
        attr.dielectric_color = 1.0
        attr.glass_reflection_color = 1.0
        attr.spec_eta = None
        attr.metallic = (
            self.metallic.eval_1(si, active) if self.has_metallic else mi.Float(0.0)
        )
        attr.clearcoat = (
            self.clearcoat.eval_1(si, active) if self.has_clearcoat else mi.Float(0.0)
        )
        attr.clearcoat_roughness = self.clearcoat_roughness.eval_1(si, active)
        attr.clearcoat_anisotropic = 0.
        attr.clearcoat_ior = self.clearcoat_ior.eval_1(si, active)
        attr.clearcoat_tint = spectral_color(self.clearcoat_tint, si, active)
        if self.cycles_tables:
            attr.metallic = dr.clip(attr.metallic, 0., 1.)
            attr.transmission = dr.clip(attr.transmission, 0., 1.)
            attr.diffuse_roughness = dr.clip(attr.diffuse_roughness, 0., 1.)
            attr.spec_ior_level = dr.maximum(attr.spec_ior_level, 0.)
            attr.roughness = dr.clip(attr.roughness, 0., 1.)
            attr.anisotropic = dr.clip(attr.anisotropic, 0., 1.)
            attr.sheen = dr.maximum(attr.sheen, 0.)
            attr.sheen_tint = dr.maximum(attr.sheen_tint, 0.)
            attr.sheen_roughness = dr.clip(attr.sheen_roughness, 0., 1.)
            attr.clearcoat = dr.maximum(attr.clearcoat, 0.)
            attr.clearcoat_tint = dr.maximum(attr.clearcoat_tint, 0.)
            attr.clearcoat_ior = dr.maximum(attr.clearcoat_ior, 1.)
            attr.clearcoat_roughness = dr.clip(attr.clearcoat_roughness, 0., 1.)
        # Cycles' SetNormal runs before the surface graph. A tangent
        # Normal Map still reads the original mesh tangent basis.
        default_normal = mi.Normal3f(0.5, 0.5, 1.0)
        if self.bump_reference is not None:
            default_normal = mi.Normal3f(self.bump_reference.eval_3(si, active))
            attr.bump_reference = dr.normalize(mi.Vector3f(default_normal * 2. - 1.))
        attr.clearcoat_normal = (
            self.clearcoat_normalmap.eval_3(si, active)
            if self.has_clearcoat_normalmap
            else default_normal
        )
        attr.normal = (
            mi.Normal3f(self.normalmap.eval_3(si, active))
            if self.has_normalmap
            else default_normal
        )
        eta = self.eta.eval_1(si, active) if self.has_eta_field else self.eta
        attr.eta = dr.maximum(eta, 1e-5) if self.cycles_tables else sanitize_eta(eta)
        attr.alpha = (
            dr.clip(self.alpha.eval_1(si, active), 0.0, 1.0)
            if self.has_alpha
            else mi.Float(1.0)
        )
        return attr

    def _sheen_frame(self, si, attr, base, coat):
        """Blend the two closure normals before any glossy corrections.

        Cycles 5.3.1 principled_bsdf_emission and OpenPBR 1.1 Fuzz use
        the coat's coverage, independently of its reflected energy. The
        shader graph defaults an unconnected Coat Normal to Geometry.Normal,
        including a preceding automatic bump from displacement.
        """
        if not (self.cycles_tables and self.has_sheen and self.has_clearcoat and
                (self.has_normalmap or self.has_clearcoat_normalmap)):
            return base
        normal = dr.lerp(mi.Vector3f(base.n), mi.Vector3f(coat.n),
                         dr.clip(attr.clearcoat, 0., 1.))
        return tangent_frame(normal, si.to_local(si.dp_du))

    @staticmethod
    def _classify_microfacets(attr):
        # Cycles kernel/closure/bsdf_microfacet.h::alpha_is_almost_specular.
        # Measure selection uses the physical widths after glossy filtering.
        # The finite GGX evaluation floor (1e-4) would erase every singular
        # event. The energy table, in contrast, sees the unfiltered widths.
        u, v = microfacet_compute_alphas(attr.roughness, attr.anisotropic,
                                          numerical_floor=0., axes=attr.specular_axes)
        attr.table_roughness = dr.safe_sqrt(dr.safe_sqrt(u * v))
        attr.alpha_squared = dr.maximum(u, attr.min_alpha) * dr.maximum(v, attr.min_alpha)
        attr.sharp = attr.alpha_squared <= 2e-10
        u, v = microfacet_compute_alphas(attr.clearcoat_roughness,
                                          attr.clearcoat_anisotropic,
                                          numerical_floor=0., axes=attr.coat_axes)
        attr.coat_table_roughness = dr.safe_sqrt(dr.safe_sqrt(u * v))
        attr.coat_alpha_squared = dr.maximum(u, attr.min_alpha) * dr.maximum(v, attr.min_alpha)
        attr.sharp_coat = attr.coat_alpha_squared <= 2e-10

    def _specular_parameters(self, attr):
        r0 = eta_to_r0(attr.eta) * 2.0 * attr.spec_ior_level
        eta = attr.spec_eta
        if eta is None:
            if self.cycles_tables:
                # Cycles bsdf_util.h::ior_from_F0 caps only the inverse
                # conversion at .99. Use signed amplitude so eta < 1
                # gives the reciprocal and the derivative at 1 is finite.
                amplitude = (attr.eta - 1.) / (attr.eta + 1.)
                level = 2. * attr.spec_ior_level
                amplitude *= dr.select(level > 0., dr.sqrt(dr.maximum(level, 1e-30)), 0.)
                amplitude = dr.clip(amplitude, -(.99 ** .5), .99 ** .5)
                eta = (1. + amplitude) / (1. - amplitude)
                # The default level bypasses the inverse in Cycles. Preserve
                # its continuous derivative for optimization at that point.
                eta = dr.replace_grad(dr.select(attr.spec_ior_level == .5,
                                                attr.eta, eta), eta)
            else:
                eta = r0_to_eta(r0)
                eta = dr.select(attr.eta < 1.0, 1.0 / eta, eta)
        return r0 * attr.spec_tint, eta

    def _reflection_compensation(self, attr, wi, fresnel_avg):
        return cycles_ggx.reflection(attr.table_roughness, wi.z, fresnel_avg)

    def _lobe_weights(
        self,
        attr: dotdict,
        ctx: mi.BSDFContext,
        sh_wi: mi.Vector3f,
        wh: mi.Vector3f,
        cc_wi: mi.Vector3f,
        glass_eta: mi.Float,
        wi_g: mi.Vector3f,
        wh_g: mi.Vector3f,
        sheen_wi: mi.Vector3f,
        skin_mixture=False,
    ):
        """
        Calculate lobe weights, sampling weights and masks.

        Runs entirely in the MIRRORED space: the callers abs `si.wi.z` unconditionally
        before building `sh_wi`/`wh`/`cc_wi`, exactly as Cycles' closures only ever see
        the flipped `sd->N`. `glass_eta` is the side-corrected relative IOR
        (`bsdf->ior = backfacing ? 1/ior : ior` in `svm/closure.h`) -- the ONE quantity
        through which the glass lobes still know which side of the interface they are on.
        """
        weights = dotdict()
        weights.diffuse = mi.UnpolarizedSpectrum(attr.diffuse)
        if self.has_thin_subsurface:
            # Cycles 5.3 bsdf_thin_subsurface_setup and OpenPBR 1.1
            # Thin-walled case. Infinitesimal sheets have no path length.
            weights.diffuse *= 1. - attr.thin_weight
            weights.thin_reflect = mi.UnpolarizedSpectrum(
                attr.thin_weight * (1. - attr.thin_forward))
            weights.thin_transmit = mi.UnpolarizedSpectrum(
                attr.thin_weight * attr.thin_forward)
        # HSR: the tint belongs on the WEIGHT, not on the albedo estimate. It used to be
        # applied to `albedos.sheen` alone -- so it governed the layering budget and, through
        # it, the lobe's sampling weight, while `_eval_pdf_impl` added the sheen value
        # UNTINTED. Budget and value disagreed by exactly the tint: with the tint at its old
        # black default the lobe was never sampled (a black base under a sheen of 1 rendered
        # 0.000000 against Cycles' 0.067688) yet still contributed to `eval`, and with a
        # white tint the furnace read 1.006160 -- energy from nothing. On the weight it is
        # counted once, in both paths.
        weights.sheen = mi.UnpolarizedSpectrum(attr.sheen) * attr.sheen_tint
        weights.clearcoat = mi.UnpolarizedSpectrum(attr.clearcoat)
        weights.metallic = mi.UnpolarizedSpectrum(attr.metallic)
        weights.specular = mi.UnpolarizedSpectrum(1.0)
        weights.trans_reflect = mi.UnpolarizedSpectrum(attr.transmission)
        weights.trans_refract = mi.UnpolarizedSpectrum(attr.transmission)

        # Only lobes with non-zero weights are considered as active
        masks = dotdict({k: (dr.mean(v) > 0.0) for k, v in weights.items()})

        # NO SIDE MASK ON ANY LOBE'S BUDGET. There used to be one: a geometric
        # `front_side` test zeroed clearcoat/metallic/specular here (it replaced an
        # earlier SHADING-horizon test, whose removal was the strong-bump deficit fix --
        # the shading-horizon rejection lives on in `_eval_pdf_impl` as
        # `incoming_above_shading`, on evaluation alone). But a side mask on the budget
        # has no Cycles analogue at all: `shader_setup_from_ray` flips `sd->N`/`sd->Ng`
        # on every backfacing hit, so every closure is built and layered on the flipped
        # frame -- there IS no back side by the time the closures exist. The callers now
        # mirror unconditionally, so `sh_wi` here is always on the incident side and the
        # cascade below is Cycles' layering verbatim on both sides of a surface.
        # History (the measured strong-bump ladder, the metal-turned-Lambertian budget
        # bug, the interior-hit budget destruction and its stopgap re-route): git log.

        # Fresnel coefficient for the main specular. `glass_eta`, not `attr.eta`: this
        # split plays the role of the fresnel INSIDE Cycles' glass closure, which reads
        # the side-corrected `bsdf->ior`. In the mirrored space `dot(sh_wi, wh)` is
        # positive on interior hits, so `mi.fresnel`'s own negative-cosine flip can no
        # longer stand in for it.
        if self.cycles_tables:
            # For the current profile only the glass closure's conditional
            # reflection probability depends on the sampled microfacet.
            mu = mi.Frame3f.cos_theta(wi_g)
            self._classify_microfacets(attr)
            # Cycles bsdf_microfacet_sample marks *only* refraction
            # singular near index matching. A mixed metal/glass surface
            # still has a finite-width metal reflection.
            attr.sharp_transmission = attr.sharp | (dr.abs(glass_eta - 1.) < 1e-4)
            r = attr.table_roughness
        else:
            F_spec_dielectric = mi.fresnel(dr.dot(sh_wi, wh), glass_eta)[0]
            masks.specular &= F_spec_dielectric > 0.0

            # Preserve the older profile's pre-layer context filtering.
            masks.diffuse &= ctx.is_enabled(+mi.BSDFFlags.DiffuseReflection)
            masks.sheen &= ctx.is_enabled(+mi.BSDFFlags.DiffuseReflection)
            masks.clearcoat &= ctx.is_enabled(+mi.BSDFFlags.GlossyReflection)
            masks.metallic &= ctx.is_enabled(+mi.BSDFFlags.GlossyReflection)
            masks.specular &= ctx.is_enabled(+mi.BSDFFlags.GlossyReflection)
            masks.trans_reflect &= ctx.is_enabled(+mi.BSDFFlags.GlossyReflection)
            masks.trans_refract &= ctx.is_enabled(+mi.BSDFFlags.GlossyTransmission)
            if self.has_alpha:
                for k in masks:
                    masks[k] &= ctx.component != mi.UInt32(self.components_mapping.null)
            masks.null = mi.Bool(ctx.is_enabled(+mi.BSDFFlags.Null))

        # Zero-out weights for lobes that are not active
        for k, v in weights.items():
            weights[k] = dr.select(masks[k], weights[k], 0.0)

        # Lobe albedos
        albedos = dotdict()

        # Compute lobe attenuation coefficients
        attenuation = mi.Float(1.0)

        # Ensure attenuation factor is in [0, 1]
        sanitize = lambda x: dr.select(dr.isfinite(x), dr.clip(x, 0, 1), 0)

        def layering(albedo, weight, attenuation):
            fraction = albedo * weight / dr.select(attenuation > 0., attenuation, 1.)
            # Cycles' maximum is an RGB rule. A wavelength's throughput
            # must be independent of the other wavelengths in its packet.
            if not mi.is_spectral:
                fraction = dr.max(fraction)
            return sanitize(attenuation * (1.0 - fraction))

        # Sheen lobe
        if self.has_sheen:
            energy = microfiber.lookup(sheen_wi.z, attr.sheen_roughness,
                                       openpbr=self.openpbr_fuzz)[2]
            albedos.sheen = mi.UnpolarizedSpectrum(energy)
            if self.openpbr_fuzz:
                # OpenPBR 1.1, Fuzz. Tint colors the reflected lobe only.
                # Even completely black fuzz reduces substrate illumination.
                attenuation = 1. - attr.sheen * energy
            elif self.cycles_tables:
                attenuation = cycles_layers.sheen_transmission(
                    attr.sheen, attr.sheen_tint, energy)
            else:
                attenuation = layering(albedos.sheen, weights.sheen, attenuation)

        # Clearcoat lobe
        if self.has_clearcoat:
            weights.clearcoat *= attenuation
            if self.cycles_tables:
                albedos.clearcoat = cycles_layers.coat_albedo(
                    attr.coat_table_roughness, cc_wi.z, attr.clearcoat_ior)
            else:
                albedos.clearcoat = microfacet_estimate_albedo(
                    MicrofacetFresnel.DIELECTRIC,
                    cc_wi,
                    attr.clearcoat_roughness,
                    r0=None,
                    eta=attr.clearcoat_ior,
                    reflection=True,
                    transmission=False,
                )
            if self.openpbr_coat:
                # OpenPBR's coating acts on the fully assembled base.
                # The outgoing angle is not known at lobe selection time.
                attr.coat_albedo = self._coat_albedo(attr, cc_wi, albedos.clearcoat)
                albedos.clearcoat = attr.coat_albedo
            elif self.cycles_tables:
                attenuation *= cycles_layers.coat_transmission(
                    attr.clearcoat, attr.clearcoat_tint, attr.clearcoat_ior, cc_wi.z,
                    albedos.clearcoat)
            else:
                attenuation = layering(albedos.clearcoat, weights.clearcoat, attenuation)
                optical_depth = 1.0 / dr.sqrt(
                    1.0 - dr.square(1.0 / attr.clearcoat_ior) * (1 - dr.square(cc_wi.z)))
                cc_tint = dr.power(attr.clearcoat_tint, optical_depth)
                attenuation *= dr.lerp(1.0, cc_tint, attr.clearcoat)

        if self.has_metallic:
            weights.metallic *= attenuation * attr.metal_scale
            # HSR: spend the budget only where the lobe SURVIVES its mask. `masks.metallic
            # &= front_side` above already zeroed this lobe on the back side, but this line
            # used the raw attribute, so on a back-side hit the metallic share was deducted
            # from the budget and then handed to a lobe with weight zero -- annihilated.
            met_frac = dr.select(masks.metallic, attr.metallic, mi.Float(0.0))
            attenuation = sanitize(attenuation * (1.0 - met_frac))
            # HSR: multiple-scattering compensation, using the `ggx_E` / `ggx_Eavg` tables
            # this branch already ships and nothing read. Applied HERE, before
            # `sampling_weights` is derived from `weights`, so the lobe-selection
            # probabilities carry the same scale the evaluation does.
            if self.multiscatter:
                average = attr.metal_color
                if attr.metal_tint is not None:
                    average = fresnel_f82_average(attr.metal_color, attr.metal_tint)
                if self.cycles_tables:
                    scale, _ = self._reflection_compensation(
                        attr, wi_g, attr.metal_scale * average)
                    weights.metallic *= scale
                else:
                    weights.metallic *= ggx_energy_compensation(
                        microfacet_table_roughness(attr.roughness, attr.anisotropic),
                        mi.Frame3f.cos_theta(sh_wi), r0=attr.metal_scale * average
                    )

        # Transmission lobe
        if self.has_transmission:
            weights.trans_reflect *= attenuation * attr.glass_reflection_color
            weights.trans_refract *= attenuation
            if self.cycles_tables:
                glass_f0 = eta_to_r0(attr.eta) * attr.spec_tint
                F_spec_dielectric = cycles_ggx.schlick(r, mu, glass_eta, glass_f0)
                F_spec_dielectric = dr.select(glass_eta == 1., 0., F_spec_dielectric)
            albedos.trans_reflect = mi.UnpolarizedSpectrum(F_spec_dielectric)
            albedos.trans_refract = mi.UnpolarizedSpectrum(
                (1.0 - F_spec_dielectric) * attr.glass_tint
            )
            # HSR: the SAME split on both sides of the interface. An interior hit used to
            # send the entire remaining budget to the transmission lobes (`trans_frac = 1`
            # on the back side) -- a stopgap for the era when the reflective lobes were
            # side-masked off and the `1 - transmission` remainder would otherwise have
            # been destroyed. Cycles has no such re-route: on a backfacing hit its
            # closures are all built on the flipped normal and the glass closure still
            # takes exactly `transmission_weight * weight`, with the remainder flowing to
            # specular and diffuse (`svm/closure.h`, `weight *= 1 - transmission_weight`
            # with no side test anywhere near it). With the unconditional mirror those
            # lobes now carry their share on interior hits, so the re-route is gone.
            attenuation = sanitize(attenuation * (1.0 - attr.transmission))
            # HSR: multiple-scattering compensation for the glass lobe, from `ggx_glass_E`.
            # Applied to BOTH halves because that table integrates the reflected and the
            # refracted albedo together -- they are one lobe as far as the energy is
            # concerned, and splitting the scale between them would be arbitrary.
            if self.multiscatter:
                if self.cycles_tables:
                    # Cycles uses the transmission color for colored glass.
                    # A black transmission tint leaves a reflective closure.
                    has_tint = (attr.glass_tint > 0. if mi.is_spectral
                                else dr.max(attr.glass_tint) > 0.)
                    fss = dr.select(has_tint, attr.glass_tint,
                                    generalized_schlick_Fss(glass_f0, glass_eta))
                    _ms_glass = cycles_ggx.transmission(r, mu, glass_eta, fss)
                else:
                    _ms_glass = ggx_energy_compensation(
                        attr.roughness, mi.Frame3f.cos_theta(sh_wi), eta=attr.eta, glass=True
                    )
                weights.trans_reflect *= _ms_glass
                weights.trans_refract *= _ms_glass

        # Specular lobe
        if self.has_specular:
            spec_r0, spec_eta = self._specular_parameters(attr)

            weights.specular *= attenuation
            no_interface = spec_eta == 1.
            if self.has_thin_film:
                # Even an index-matched substrate can carry a reflective film.
                no_interface &= attr.thin_film[0] <= cycles_thin_film.CUTOFF
            weights.specular[no_interface] = mi.UnpolarizedSpectrum(0.0)

            if self.cycles_tables:
                albedos.specular = cycles_ggx.schlick(r, mu, spec_eta, spec_r0)
            else:
                albedos.specular = microfacet_estimate_albedo(
                    MicrofacetFresnel.GENERALIZED_SCHLICK,
                    sh_wi,
                    attr.roughness,
                    r0=spec_r0,
                    eta=spec_eta,
                    reflection=True,
                    transmission=False,
                )
            albedos.specular[attr.spec_ior_level == 0.0] = 0.0
            if self.has_thin_film:
                # Cycles uses the smooth directional response for layering
                # when there is no roughness-aware thin-film lookup.
                albedos.specular = cycles_thin_film.dielectric(
                    mu, spec_eta, spec_r0, attr.thin_film, albedos.specular)
            # HSR: THE SPECULAR LOBE'S SINGLE-SCATTERING LOSS, SPENT THE WAY CYCLES SPENDS IT.
            #
            # `microfacet_estimate_albedo` returns the roughness-aware FRESNEL reflectance,
            # while a single-scattering lobe only DELIVERS reflectance * E(roughness, mu).
            # The `reflectance * (1 - E)` difference has to go somewhere, and the choice is
            # not free -- it is the whole content of Blender's GGX / MULTI_GGX enum:
            #
            #   GGX       Cycles LOSES it. `bsdf_microfacet_estimate_albedo` carries no
            #             `energy_scale` term (checked in `kernel/closure/bsdf_microfacet.h`),
            #             so the substrate is attenuated by the full Fresnel reflectance and
            #             the lobe under-delivers. The scene is darker, and that is Cycles'
            #             documented single-scattering deficit rather than a bug to repair.
            #   MULTI_GGX Cycles RECOVERS it INTO THE SPECULAR LOBE, via
            #             `microfacet_ggx_preserve_energy`, and leaves the substrate budget
            #             alone.
            #
            # This branch used to do NEITHER: it multiplied the LAYERING budget by E, which
            # hands the missing energy DOWN to the diffuse substrate, unconditionally and in
            # both modes. That conserves energy, so a white-base furnace read correctly and
            # the defect hid there -- but it is wrong three ways at once. It pays the energy
            # out DIFFUSE instead of specular (wrong direction, wrong lobe), tinted by
            # `base_color` instead of by the Fresnel term (wrong colour), and it fires under
            # GGX where Cycles genuinely loses the energy (wrong mode). A black substrate
            # loses the recovery entirely, which is where the furnace cannot see it.
            #
            # MEASURED, on the Blender 4.1 splash scene at 128 spp / max_bounces 32, every
            # material overridden to one Principled BSDF (base 0.5) -- the arm that exposed
            # this. Mitsuba's response to the enum was ZERO at every roughness while Cycles'
            # rose monotonically, because both of Mitsuba's arms were doing the substrate
            # handoff:
            #
            #     roughness   mi GGX->MULTI_GGX   cy GGX->MULTI_GGX
            #        0.2           +0.026%             +0.368%
            #        0.5           +0.005%             +2.219%
            #        0.8           -0.014%             +4.714%
            #        1.0           +0.022%             +6.193%
            #
            # The metallic lobe already had this right (it compensates the WEIGHT, above),
            # which is why the same ladder's metal arm tracked Cycles to within 0.7 points
            # (+13.62% vs +14.36%) -- the dielectric lobe was the one still unfixed.
            if self.multiscatter:
                # Cycles' net scale on the lobe is `S = 1 + Fms * (1-E)/E` with
                # `Fms = Fss * E_avg / (1 - Fss * (1 - E_avg))`. `ggx_energy_compensation` is
                # the identical Kulla-Conty expression with `F_avg` in place of `Fss`, so
                # passing Cycles' own `Fss` as `r0` reproduces it rather than approximating.
                fss = generalized_schlick_Fss(spec_r0, spec_eta)
                if self.cycles_tables:
                    _S, energy = self._reflection_compensation(attr, wi_g, fss)
                else:
                    _S = ggx_energy_compensation(
                        microfacet_table_roughness(attr.roughness, attr.anisotropic),
                        mi.Frame3f.cos_theta(sh_wi), r0=fss)
                    energy = ggx_directional_albedo(
                        microfacet_table_roughness(attr.roughness, attr.anisotropic),
                        mi.Frame3f.cos_theta(sh_wi))
                # THE SPLIT MATTERS, AND GETTING IT WRONG COSTS THE WHOLE EFFECT.
                #
                # Cycles spends `S` in two places that are NOT interchangeable. It scales the
                # EVALUATION by `energy_scale = 1/E`, and it scales the stored WEIGHT by
                # `darkening = S*E` -- and only the second reaches the layering budget, because
                # the budget is `bsdf_albedo` = weight x estimate and `energy_scale` is applied
                # later, at eval. So the substrate is attenuated by `albedo * S * E` while the
                # lobe delivers `albedo * S`.
                #
                # Boosting the weight BEFORE `layering` instead makes the diffuse substrate
                # give up exactly what the specular lobe gains, and the render does not move.
                # Measured that way: scene gain +0.091% where Cycles reads +2.219% (roughness
                # 0.5, 128 spp, 32 bounces). The white furnace hid it -- it scored +0.008% --
                # while the BLACK-base control showed the full +2.48% at roughness 0.8, because
                # with `base_color` 0 there is no substrate for the boost to be stolen back by.
                # A control that only works on one of the two arms is the tell.
                darkening = _S * energy
            else:
                # Plain GGX: Cycles sets neither term, so the substrate is attenuated by the
                # full Fresnel reflectance while the lobe delivers only `reflectance * E`.
                # The difference is LOST, and that loss is what the enum exists to switch off.
                darkening = 1.

            effective_albedo = albedos.specular * darkening
            if self.cycles_tables:
                # closure_layer_albedo() takes the maximum of the Fresnel
                # albedo alone. The closure weight includes the (colored)
                # multiscatter darkening and the remaining layer budget.
                # Reducing their product instead leaks the strongest tint
                # into all three channels, even under a neutral substrate.
                albedo = albedos.specular if mi.is_spectral else dr.max(albedos.specular)
                spent = weights.specular * darkening * albedo
                attenuation = dr.minimum(dr.maximum(attenuation - spent, 0.), attenuation)
            else:
                attenuation = layering(effective_albedo, weights.specular, attenuation)
            if skin_mixture:
                # Cycles stores the Fresnel and darkening multipliers before
                # applying the microfacet energy compensation at evaluation.
                glossy = (dr.mean(weights.specular) * dr.mean(albedos.specular)
                          * dr.mean(mi.UnpolarizedSpectrum(darkening)))
                layer = mi.Color3f(attenuation)
                skin = dr.sum(dr.minimum(attr.base_color, 1.) * layer)
                skin = dr.select(skin >= 3.e-5, skin, 0.)
                total = skin + glossy
                norm = dr.detach(dr.rcp(dr.select(total > 0., total, 1.)))
                return layer, dr.detach(skin) * norm, dr.detach(glossy) * norm
            albedos.specular = effective_albedo
            if self.multiscatter:
                weights.specular *= _S

            # OpenPBR specular_color tints the exterior reflection only.
            # Compute transmission into the diffuse layer from the untinted
            # dielectric. Blender already includes its tint in spec_r0.
            weights.specular *= attr.dielectric_color

        # Diffuse lobe
        weights.diffuse *= attenuation
        if self.owner_local_skin_layer:
            # Directional methods describe the ordinary surface branch alone.
            weights.diffuse = mi.UnpolarizedSpectrum(0.)
            masks.diffuse = mi.Bool(False)
        albedos.diffuse = mi.UnpolarizedSpectrum(attr.base_color)
        if self.has_thin_subsurface:
            weights.thin_reflect *= attenuation
            weights.thin_transmit *= attenuation
            albedos.thin_reflect = albedos.thin_transmit = attr.thin_color

        if self.cycles_tables:
            # A context restricts the measure and sampled components, without
            # removing the attenuation of a masked layer from its substrate.
            flags, component = mi.BSDFFlags, self.components_mapping

            def enabled(index, sharp, reflection=True):
                glossy = flags.GlossyReflection if reflection else flags.GlossyTransmission
                delta = flags.DeltaReflection if reflection else flags.DeltaTransmission
                return dr.select(sharp, mi.Bool(ctx.is_enabled(+delta, index)),
                                 mi.Bool(ctx.is_enabled(+glossy, index)))

            diffuse = ctx.is_enabled(+flags.DiffuseReflection, component.diffuse)
            masks.diffuse &= diffuse
            masks.sheen &= diffuse
            if self.has_thin_subsurface:
                masks.thin_reflect &= diffuse
                masks.thin_transmit &= ctx.is_enabled(
                    +flags.DiffuseTransmission, component.thin_transmit)
            reflection = enabled(component.specular, attr.sharp)
            masks.metallic &= reflection
            masks.specular &= reflection
            if self.has_clearcoat:
                masks.clearcoat &= enabled(component.clearcoat, attr.sharp_coat)
            if self.has_transmission:
                masks.trans_reflect &= enabled(component.trans_reflect, attr.sharp) & (glass_eta != 1.)
                masks.trans_refract &= enabled(component.trans_refract, attr.sharp_transmission, False)
            if self.has_alpha:
                masks.null = mi.Bool(ctx.is_enabled(+flags.Null, component.null))
            for k in weights:
                weights[k] = dr.select(masks[k], weights[k], 0.)

        # Negative weights not allowed
        for k, v in weights.items():
            weights[k] = dr.maximum(v, 0.0)

        # Compute lobe sampling weights
        sampling_weights = dotdict()
        for k, v in weights.items():
            sampling_weights[k] = dr.mean(weights[k])

        # Account for lobe albedos in sampling weights
        for k, v in albedos.items():
            sampling_weights[k] *= dr.mean(albedos[k])

        if self.openpbr_coat:
            # Use the incoming angle on both crossings for sampling only.
            # The same direction-independent probabilities enter eval_pdf.
            self._coat_underlayer(attr, sampling_weights, cc_wi.z, cc_wi.z, sampling=True)

        if self.cycles_tables and self.has_transmission:
            # Choose a closure with a direction-independent probability,
            # then split the glass interval using this microfacet's Fresnel
            # coefficients. Renormalizing all lobes *after* a tinted split
            # would couple the diffuse sampling density to an unrelated GGX
            # half-vector computed from the same 2D variate.
            glass = sampling_weights.trans_reflect + sampling_weights.trans_refract
            cosine = dr.select(attr.sharp, wi_g.z, dr.dot(wi_g, wh_g))
            fresnel = fresnel_generalized_schlick(cosine, glass_f0, glass_eta)
            fresnel = dr.select(glass_eta == 1., 0., fresnel)
            reflection = dr.select(masks.trans_reflect,
                                   dr.mean(fresnel * attr.glass_reflection_color), 0.)
            refraction = dr.select(masks.trans_refract,
                                   dr.mean((1. - fresnel) * attr.glass_tint), 0.)
            total = reflection + refraction
            p = dr.select(total > 0., reflection / dr.select(total > 0., total, 1.),
                          dr.select(masks.trans_reflect, 1., 0.))
            sampling_weights.trans_reflect = glass * p
            sampling_weights.trans_refract = glass * (1. - p)

        # Normalize and detach the sampling weights
        # A black diffuse surface with specular disabled absorbs all
        # incident light. Preserve a possible null lobe there as well.
        total = sum(sampling_weights.values())
        normalization = dr.rcp(dr.select(total > 0, total, 1.0))
        for k, v in sampling_weights.items():
            sampling_weights[k] = dr.detach(v * normalization)

        if self.has_alpha:
            opacity = attr.alpha
            if self.cycles_tables:
                # A null-only request samples the null event with probability
                # one. A restricted surface request removes the null interval.
                has_surface = (total > 0.) | (opacity >= 1.)
                opacity = dr.select(masks.null, dr.select(has_surface, opacity, 0.), 1.)
                opacity = dr.detach(opacity)
            for k in sampling_weights:
                sampling_weights[k] *= opacity
            sampling_weights.null = 1.0 - opacity

        return weights, sampling_weights, masks

    def _valid_reflection_frame(self, si, frame, wiz0, attr, use_rot=True):
        """Cycles' `maybe_ensure_valid_specular_reflection` (`kernel/closure/bsdf_util.h`),
        as a FRAME for the glossy lobes -- piece 3 of the bump-map correction.

        If the closure normal would specularly reflect the view ray into the lower
        hemisphere of the GEOMETRIC surface, rotate it toward the geometric normal just
        far enough that the reflection clears a threshold (`min(0.9*dot(Ng,I), 0.01)`).
        Cycles applies the corrected normal to the metallic, specular and transmission
        microfacet closures ONLY -- the diffuse-range closures keep the uncorrected one
        (`svm/closure.h`: `bsdf->N = valid_reflection_N` on those three, plain `N` on
        Oren-Nayar) -- and the caller here mirrors that split. Wiring the whole frame
        through the existing `compute_frame(..., correction=True)` helper would move the
        diffuse lobe too, which is a different model; that is why this is per-lobe.

        FRAME BOOKKEEPING, which is where a faithful transcription can silently break:
        everything here lives in `si`'s local frame, where the SMOOTH shading normal is
        (0,0,1) and the geometric normal is `si.to_local(si.n)` -- NOT (0,0,1) on a
        smooth-shaded mesh, which is exactly why the correction also fires without any
        normal map, as it does in Cycles (`isequal(sd->Ng, N)` compares against the
        GEOMETRIC normal). Two conventions have to be reconciled:

        * the two-sided path mirrors `si.wi.z` about the tangent plane instead of
          flipping the frame, so the geometric normal must be mirrored the same way --
          `wiz0` carries the PRE-mirror sign of `si.wi.z` for that;
        * Cycles' `shader_setup_from_ray` flips `sd->Ng` onto the incident side of a
          backfacing hit (the `kernel_assert(Iz >= 0)` invariant). Flipping our mirrored
          `ng` to the hemisphere of the view direction reproduces that invariant for the
          one-sided interior-hit case (glass) as well.

        The quartic solve is the kernel's, term for term; the only additions are the
        `dr.maximum(..., eps)` guards on the two divisions, which Cycles leaves bare
        because its scalar path never evaluates the masked-out lanes.
        """
        n = mi.Vector3f(frame.n)

        ng = si.to_local(mi.Vector3f(si.n))
        # Mirror into the same reflected local space the unconditional mirror put
        # `si.wi` in (the mirror negates z only), then flip onto the incident side --
        # Cycles' backfacing flip of `sd->Ng`.
        ng.z = dr.mulsign(ng.z, wiz0)
        wi = si.wi
        ng = dr.mulsign(ng, dr.dot(ng, wi))

        n_out = cycles_layers.valid_reflection_normal(n, ng, wi)

        # Rebuild the frame exactly as `compute_normalmap_frame` does, tangent included,
        # so the anisotropic rotation survives the correction.
        dp_du = mi.Vector3f(si.dp_du)
        if use_rot and attr.anisotropic_rot is not None:
            dp_du = mi.Transform4f().rotate(si.n, attr.anisotropic_rot * 360.0) @ dp_du
        dp_du = si.to_local(dp_du)
        return tangent_frame(n_out, dp_du)

    def _bump_shadowing(self, frame, wo, reference=None):
        """Cycles' `bump_shadowing_term` (`kernel/closure/bsdf.h`).

        Returns `(keep, soft)`: a mask that rejects light leaking through the geometry, and
        a multiplicative shadowing factor. Both are identities wherever the closure normal
        equals the smooth one, so a material with no normal map pays nothing.

        WHY THIS EXISTS, MEASURED. Without it Mitsuba reproduces the render Cycles produces
        with `use_bump_map_correction` DISABLED, which is a different picture: on a plane
        with a constant tilted normal map under a single delta sun, mi/cy against the
        correction-OFF arm is 1.0000 at sun tilts of 89, 85, 80, 70 and 45 degrees, while
        against the ON arm it is 5.5884, 1.6272, 1.2080, 1.0559, 1.0078. The error is
        concentrated at grazing incidence and reaches 5.6x. A control arm with an
        unperturbed normal map matched at 1.0000 across the same sweep, so that gap is this
        term and not the scene.

        THE TWO HALVES HAVE DIFFERENT SCOPE, which is not a detail:

        * `keep` is a hemisphere-consistency test. `dot(Ns, I) * dot(Ns, N') * dot(N', I)`
          is negative exactly when `I` and `N'` sit on opposite sides of the SMOOTHED
          surface, i.e. when normal mapping has let light through the back of geometry that
          is supposed to be opaque. Cycles applies it to every closure on eval and to
          diffuse ones only when sampling -- so that a sampled specular direction is not
          killed outright. The caller handles the selected lobe separately.
        * `soft` is a GGX shadowing-masking term standing in for the microsurface the normal
          map implies, and Cycles applies it to DIFFUSE-range closures only. That range
          includes sheen (`CLOSURE_BSDF_SHEEN_ID` sits between `CLOSURE_BSDF_DIFFUSE_ID` and
          `CLOSURE_BSDF_TRANSLUCENT_ID`), which is why the caller applies it to the sheen
          lobe as well as the diffuse one.

        All vectors are local. The usual Ns is (0, 0, 1). Automatic
        displacement bump replaces sd->N, including in this test, even
        when a linked normal supplies a different closure normal.

        ONE DELIBERATE DIVERGENCE: Cycles also returns 1 for `PRIMITIVE_CURVE`, because a
        curve's `sd->N` is not a surface normal. This BSDF is never bound to a curve by the
        Blender exporter (hair goes to a different node), so the guard has no analogue here
        and is not stubbed in.

        Based on "A Microfacet-Based Shadowing Function to Solve the Bump Terminator
        Problem", Estevez, Lecocq and Stein.
        """
        # N' is ALREADY in `si`'s local frame: `compute_normalmap_frame` builds it as
        # `normalize(2 * normal - 1)`, a tangent-space vector, and returns `Frame3f([0,0,1])`
        # when there is no normal map. So it is used directly -- `si.to_local` here would
        # apply a second world-to-local transform and silently corrupt `cos_d`.
        #
        # This also settles the two-sided case without a flip. `_eval_pdf_impl` mirrors
        # `wo_.z` and `si.wi.z` about the tangent plane rather than flipping the frame, so a
        # back-face hit is evaluated in a reflected local space whose +z is the incident
        # side. A tangent-space normal map is defined relative to its own face, so `frame.n`
        # is already expressed in that same reflected space -- which is exactly the
        # assumption the surrounding code makes when it calls `frame.to_local(si.wi)`.
        n_c = mi.Vector3f(frame.n)

        cos_ns_i = wo.z if reference is None else dr.dot(reference, wo)
        cos_ns_n = n_c.z if reference is None else dr.dot(reference, n_c)
        cos_n_i = dr.dot(n_c, wo)            # dot(N', I)

        keep = (cos_ns_i * cos_ns_n * cos_n_i) >= 0.0

        if not self.bump_map_correction:
            # The material turned the correction off. The rejection is part of the same
            # switch in Cycles (`SD_USE_BUMP_MAP_CORRECTION` gates the softening only, but
            # the rejection is reached first and is unconditional), so keep it and drop the
            # softening alone -- matching the kernel's control flow rather than the name.
            return keep, mi.Float(1.0)

        cos_i = dr.abs(cos_ns_i)
        cos_d = dr.abs(cos_ns_n)

        tan2_d = dr.rcp(dr.maximum(dr.square(cos_d), 1e-12)) - 1.0
        alpha2 = dr.clip(0.125 * tan2_d, 0.0, 1.0)
        tan2_i = dr.maximum(dr.rcp(dr.maximum(dr.square(cos_i), 1e-12)) - 1.0, 0.0)
        # bsdf_G<GGX>(alpha2, cos_N) = 1 / (1 + lambda), Heitz eq. 72
        lam = 0.5 * (dr.sqrt(1.0 + alpha2 * tan2_i) - 1.0)
        soft = dr.rcp(1.0 + lam)

        # Cycles' early-outs, in its order: an unperturbed or grazing-to-degenerate
        # configuration is left alone, and a vanishing `cos_i` is fully shadowed.
        soft = dr.select((cos_d >= 1.0) | (cos_i >= 1.0), mi.Float(1.0), soft)
        soft = dr.select(cos_i < 1e-6, mi.Float(0.0), soft)
        if reference is not None:
            soft = dr.select(dr.squared_norm(reference - n_c) == 0., 1., soft)
        return keep, soft

    def _eval_pdf_impl(self, attr, ctx, si, wo_, active, selected=None, wiz0=None):
        # Two-sided
        wo_ = mi.Vector3f(wo_)
        si = mi.SurfaceInteraction3f(si)
        # `wiz0` is the PRE-mirror sign of `si.wi.z`, which the geometric normal below
        # needs. An integrator's eval/pdf call passes an unmirrored `si`, so it is
        # captured here; `_sample_impl` calls in with an `si` whose `wi.z` was ALREADY
        # abs'd, so it must pass its own pre-flip copy -- otherwise a
        # back-face sample's `bs.pdf` is computed in a differently-mirrored glossy
        # frame than the integrator's `pdf()` query for the same direction (MIS bias).
        if wiz0 is None:
            wiz0 = mi.Float(si.wi.z)
        # THE MIRROR IS UNCONDITIONAL, matching Cycles' `shader_setup_from_ray`, which
        # flips `sd->N` and `sd->Ng` on EVERY backfacing hit -- there is no un-flipped
        # shading in that engine. A transmissive material cannot be wrapped in
        # `twosided`, so its interior hits used to arrive here un-mirrored and every
        # reflective lobe died on its own side tests; the `1 - transmission` budget was
        # then re-routed to the glass lobes (`_lobe_weights`' old back-side override),
        # which is a different interior model than Cycles' (all closures alive on the
        # flipped frame). The glass lobes keep their inside/outside physics through
        # `glass_eta` below -- Cycles' `bsdf->ior = backfacing ? 1/ior : ior`
        # (`svm/closure.h`); the specular lobe's eta is NOT flipped there, and is not
        # flipped here.
        wo_.z = dr.mulsign(wo_.z, si.wi.z)
        si.wi.z = dr.abs(si.wi.z)
        glass_eta = dr.select(wiz0 >= 0.0, attr.eta, dr.rcp(attr.eta))

        # Apply normalmap
        frame = compute_normalmap_frame(si, attr.normal, rot=attr.anisotropic_rot)
        wi = frame.to_local(si.wi)
        wo = frame.to_local(wo_)

        # Compute half vector. In the mirrored space a refraction configuration has its
        # relative IOR inverted on interior hits, so the half-vector uses `glass_eta`.
        # At exact matching, the transmitted half vector is undefined.
        # The continuous glass PDF and value are both masked off. Use
        # a finite auxiliary half vector in those inactive lanes.
        half_eta = dr.select(glass_eta == 1., 2., glass_eta) if self.cycles_tables else glass_eta
        wh = half_vector(wi, wo, half_eta)

        # Cycles' bump-map correction, piece 3: the GLOSSY lobes see a closure normal
        # raised so the specular reflection clears the geometric surface; the
        # diffuse-range lobes keep the uncorrected frame. See `_valid_reflection_frame`.
        if self.bump_map_correction:
            g_frame = self._valid_reflection_frame(si, frame, wiz0, attr)
        else:
            g_frame = frame
        wi_g = g_frame.to_local(si.wi)
        wo_g = g_frame.to_local(wo_)
        wh_g = half_vector(wi_g, wo_g, half_eta)

        # Apply normalmap for clearcoat lobe. Cycles gives the coat its OWN copy of the
        # ensure-valid correction (`svm/closure.h`: `valid_coat_normal =
        # maybe_ensure_valid_specular_reflection(sd, coat_normal)`) and uses it both for
        # the coat closure and for the tint's optical depth (`cosNI = dot(sd->wi,
        # valid_coat_normal)`), so the corrected frame feeds everything downstream of
        # `cc_wi`. The coat is isotropic (`bsdf->T = zero_float3()`), hence use_rot=False.
        cc_frame = compute_normalmap_frame(si, normal=attr.clearcoat_normal)
        sheen_frame = self._sheen_frame(si, attr, frame, cc_frame)
        sheen_wi = sheen_frame.to_local(si.wi) if sheen_frame is not frame else wi
        sheen_wo = sheen_frame.to_local(wo_) if sheen_frame is not frame else wo
        if self.bump_map_correction and self.has_clearcoat:
            cc_frame = self._valid_reflection_frame(si, cc_frame, wiz0, attr,
                                                    use_rot=False)
        cc_wi = cc_frame.to_local(si.wi)

        # Compute lobe weights and sample weights
        weights, sampling_weights, masks = self._lobe_weights(
            attr, ctx, wi, wh, cc_wi, glass_eta, wi_g, wh_g, sheen_wi
        )
        if self.openpbr_coat:
            self._coat_underlayer(attr, weights, cc_wi.z, cc_frame.to_local(wo_).z)

        # Shading and geometric horizon validity flags
        reflect_geom = is_reflection(si.wi, wo_)
        refract_geom = is_refraction(si.wi, wo_)
        reflect_shading = is_reflection(wi, wo)
        refract_shading = is_refraction(wi, wo)
        # The glossy lobes test their OWN (corrected) closure normal, exactly as Cycles'
        # `bsdf_microfacet_eval` tests `sc->N` after `bsdf->N = valid_reflection_N`.
        reflect_shading_g = is_reflection(wi_g, wo_g)
        refract_shading_g = is_refraction(wi_g, wo_g)

        # THE DIFFUSE-RANGE LOBES TEST ONLY THE OUTGOING DIRECTION against the closure
        # normal. Cycles' `bsdf_diffuse_eval` and `bsdf_sheen_eval` both declare their
        # incident direction as `const float3 /*wi*/` -- unnamed, unused -- and return
        # `max(dot(N', wo), 0)`; `bsdf_oren_nayar_eval` gates on `cosNO > 0` and CLAMPS the
        # view term rather than rejecting on it. Only the MICROFACET lobes reject
        # `cos_NI <= 0` (`bsdf_microfacet_eval`), so only they keep the two-direction test.
        #
        # THIS CHANGE ON ITS OWN IS A MEASURED NO-OP, and it is written down that way because
        # the opposite was nearly written down. Relaxing these two masks was tried FIRST, as
        # a fix for the strong-bump deficit, and the panel came back BIT-IDENTICAL: the
        # hypothesis was right about the mechanism and wrong about the site, because
        # `_lobe_weights` had already zeroed `weights.diffuse` and `weights.sheen` through
        # its own `&= front_side`, so a relaxed mask here had nothing left to admit. The
        # parity numbers belong to that fix and are recorded beside it. Both edits are
        # required and neither moves a pixel alone -- which is exactly why the no-op result
        # must not be read as "this line was already correct".
        #
        # `reflect_geom` stays. It is Cycles' smooth-surface condition, which that engine
        # applies through `bump_shadowing_term` rather than in the closure.
        outgoing_above_shading = mi.Frame3f.cos_theta(wo) > 0.0
        # EVERY microfacet closure tests the view against the closure normal:
        # `bsdf_microfacet_eval` opens with `cos_NI <= 0 -> zero_spectrum()`, commented
        # "Incoming direction has to be in the upper hemisphere (Cycles convention)", and it
        # is the shared entry for the reflective, refractive AND glass closures alike. That
        # test used to live in `_lobe_weights` as `&= front_side`, where it also silently
        # governed the layering budget; it is here now so it governs evaluation and nothing
        # else.
        #
        # NOT a bare `cos_theta(wi) > 0`. The Cycles convention holds because
        # `shader_setup_from_ray` FLIPS `sd->N` (and `sd->Ng`) on a backfacing hit, so
        # `cos_NI > 0` there describes the side the ray actually arrived from. Mitsuba keeps
        # the un-flipped frame for a one-sided BSDF, so the faithful transcription is the
        # SAME-SIGN test below: the closure normal and the geometric normal must agree about
        # which side the view is on. Spelling it `cos_theta(wi) > 0` would reject every
        # interior hit on a glass material -- which is not a normal-map case at all, and
        # would have been a much larger regression than the one being fixed.
        #
        # `reflect_shading` is not a substitute: it compares `wi` against `wo`, so it admits
        # the case where BOTH sit below the closure horizon on a geometrically front-facing
        # hit, which Cycles rejects outright.
        incoming_above_shading = (mi.Frame3f.cos_theta(wi)
                                  * mi.Frame3f.cos_theta(si.wi)) > 0.0
        incoming_above_shading_g = (mi.Frame3f.cos_theta(wi_g)
                                    * mi.Frame3f.cos_theta(si.wi)) > 0.0
        masks.diffuse &= reflect_geom & outgoing_above_shading
        if self.has_clearcoat:
            masks.clearcoat &= reflect_geom & (cc_wi.z > 0.0) & (cc_frame.to_local(wo_).z > 0)
        masks.sheen &= reflect_geom & (sheen_wo.z > 0.)
        masks.metallic &= reflect_geom & reflect_shading_g & incoming_above_shading_g
        masks.specular &= reflect_geom & reflect_shading_g & incoming_above_shading_g
        masks.trans_reflect &= reflect_geom & reflect_shading_g & incoming_above_shading_g
        masks.trans_refract &= refract_geom & refract_shading_g & incoming_above_shading_g
        if self.cycles_tables:
            # A Dirac mass has zero density in the solid-angle measure.
            masks.clearcoat &= ~attr.sharp_coat
            masks.metallic &= ~attr.sharp
            masks.specular &= ~attr.sharp
            masks.trans_reflect &= ~attr.sharp
            masks.trans_refract &= ~attr.sharp_transmission
        if self.has_transmission:
            # The correlated Smith implementation deliberately bypasses the
            # VNDF orientation test. A transmission half-vector must see the
            # incident and outgoing directions on its front and back sides,
            # respectively. Otherwise no sampled microfacet can produce wo.
            masks.trans_refract &= (dr.dot(wi_g, wh_g) > 0.) & (dr.dot(wo_g, wh_g) < 0.)

        # Cycles samples one closure and evaluates every other closure, even
        # during a BSDF continuation. Only the picked closure keeps its
        # sampled PDF across the bump horizon. Diffuse-range samples also
        # lose their value there; glossy samples retain it. A type flag alone
        # cannot distinguish, for example, base specular from clearcoat.
        def support(lobe, visible):
            return visible if selected is None else visible | selected[lobe]

        reference = attr.bump_reference
        bump_keep, bump_soft = self._bump_shadowing(frame, wo_, reference)
        bump_soft = dr.select(bump_keep, bump_soft, 0.)
        masks.diffuse &= support("diffuse", bump_soft > 0.)
        if self.has_sheen:
            sheen_soft = bump_soft
            if sheen_frame is not frame:
                keep, soft = self._bump_shadowing(sheen_frame, wo_, reference)
                sheen_soft = dr.select(keep, soft, 0.)
            masks.sheen &= support("sheen", sheen_soft > 0.)
        if self.has_thin_subsurface:
            masks.thin_reflect &= (reflect_geom & outgoing_above_shading
                                   & support("thin_reflect", bump_soft > 0.))
            masks.thin_transmit &= (refract_geom & (wo.z < 0.)
                                    & support("thin_transmit", bump_soft > 0.))

        glossy_keep, _ = self._bump_shadowing(g_frame, wo_, reference)
        if self.has_clearcoat:
            coat_keep = bump_keep
            if self.bump_reference is not None or (
                    self.cycles_tables and (self.has_normalmap or self.has_clearcoat_normalmap)):
                coat_keep, _ = self._bump_shadowing(cc_frame, wo_, reference)
            masks.clearcoat &= support("clearcoat", coat_keep)
        masks.metallic &= support("metallic", glossy_keep)
        masks.specular &= support("specular", glossy_keep)
        masks.trans_reflect &= support("trans_reflect", glossy_keep)
        masks.trans_refract &= support("trans_refract", glossy_keep)

        # Initializing the output PDF and BSDF values
        pdf = mi.Float(0.0)
        value = mi.Spectrum(0.0)

        # Sheen evaluation
        if self.has_sheen:
            sheen_value, sheen_pdf = microfiber.eval_pdf(
                sheen_wi, sheen_wo, attr.sheen_roughness, openpbr=self.openpbr_fuzz)
            pdf[masks.sheen] += sampling_weights.sheen * sheen_pdf
            value[masks.sheen] += (mi.Spectrum(weights.sheen)
                                   * mi.Spectrum(sheen_value)
                                   * mi.Spectrum(sheen_soft))

        # Clearcoat lobe
        if self.has_clearcoat:
            cc_value, cc_pdf = MicrofacetLobe.eval_pdf(
                cc_wi,
                cc_frame.to_local(wo_),
                reflection=True,
                roughness=attr.clearcoat_roughness,
                min_alpha=attr.min_alpha,
                axes=attr.coat_axes,
                fresnel_mode=MicrofacetFresnel.DIELECTRIC,
                eta=attr.clearcoat_ior,
                anisotropic=attr.clearcoat_anisotropic,
                correlated_shadow_masking=True,
            )

            value[masks.clearcoat] += mi.Spectrum(weights.clearcoat) * mi.Spectrum(
                cc_value
            )
            pdf[masks.clearcoat] += sampling_weights.clearcoat * cc_pdf

        # Metallic component based on Schlick
        if self.has_metallic:
            metal_value, metal_pdf = MicrofacetLobe.eval_pdf(
                wi_g,
                wo_g,
                reflection=True,
                roughness=attr.roughness,
                min_alpha=attr.min_alpha,
                axes=attr.specular_axes,
                anisotropic=attr.anisotropic,
                fresnel_mode=MicrofacetFresnel.APPROXIMATED_SCHLICK,
                r0=attr.metal_color,
                eta=attr.eta,
                f82_tint=attr.metal_tint,
                correlated_shadow_masking=self.cycles_tables,
            )

            value[masks.metallic] += mi.Spectrum(weights.metallic) * mi.Spectrum(
                metal_value
            )
            pdf[masks.metallic] += sampling_weights.metallic * metal_pdf

        # Glass lobe. `eta=glass_eta` is the side-corrected IOR -- Cycles'
        # `bsdf->ior = backfacing ? 1/ior : ior` -- which its fresnel ALSO reads
        # (`microfacet_fresnel` passes `bsdf->ior` into the real-Fresnel curve).
        # `r0` stays on `attr.eta`: Cycles builds `fresnel->f0` from the UN-flipped ior
        # (`generalized_schlick_setup(ior, ...)`), and `F0_from_ior` is reciprocal-
        # symmetric anyway, so the two spellings agree.
        if self.has_transmission:
            reflect_value, reflect_pdf = MicrofacetLobe.eval_pdf(
                wi_g,
                wo_g,
                reflection=True,
                roughness=attr.roughness,
                min_alpha=attr.min_alpha,
                axes=attr.specular_axes,
                anisotropic=attr.anisotropic,
                fresnel_mode=MicrofacetFresnel.GENERALIZED_SCHLICK,
                eta=half_eta,
                r0=eta_to_r0(attr.eta) * attr.spec_tint,
                correlated_shadow_masking=True,
            )
            value[masks.trans_reflect] += mi.Spectrum(
                weights.trans_reflect
            ) * mi.Spectrum(reflect_value)
            pdf[masks.trans_reflect] += sampling_weights.trans_reflect * reflect_pdf

            refract_value, refract_pdf = MicrofacetLobe.eval_pdf(
                wi_g,
                wo_g,
                reflection=False,
                roughness=attr.roughness,
                min_alpha=attr.min_alpha,
                axes=attr.specular_axes,
                anisotropic=attr.anisotropic,
                fresnel_mode=MicrofacetFresnel.GENERALIZED_SCHLICK,
                eta=half_eta,
                r0=eta_to_r0(attr.eta) * attr.spec_tint,
                correlated_shadow_masking=True,
            )
            value[masks.trans_refract] += (
                mi.Spectrum(weights.trans_refract)
                * mi.Spectrum(refract_value)
                * mi.Spectrum(attr.glass_tint)
            )
            pdf[masks.trans_refract] += sampling_weights.trans_refract * refract_pdf

        # Specular reflection lobe
        if self.has_specular:
            spec_r0, spec_eta = self._specular_parameters(attr)

            spec_value, spec_pdf = MicrofacetLobe.eval_pdf(
                wi_g,
                wo_g,
                reflection=True,
                roughness=attr.roughness,
                min_alpha=attr.min_alpha,
                axes=attr.specular_axes,
                anisotropic=attr.anisotropic,
                fresnel_mode=MicrofacetFresnel.GENERALIZED_SCHLICK,
                r0=spec_r0,
                eta=spec_eta,
                film=attr.thin_film,
            )

            value[masks.specular] += mi.Spectrum(weights.specular) * mi.Spectrum(
                spec_value
            )
            pdf[masks.specular] += sampling_weights.specular * spec_pdf

        if True:
            # Adding diffuse lobe
            diffuse_value, diffuse_pdf = OrenNayarLobe.eval_pdf(
                wi, wo, attr.base_color, attr.diffuse_roughness
            )
            value[masks.diffuse] += (
                mi.Spectrum(diffuse_value)
                * mi.Spectrum(weights.diffuse)
                * mi.Spectrum(attr.base_color)
                * mi.Spectrum(bump_soft)
            )
            pdf[masks.diffuse] += sampling_weights.diffuse * diffuse_pdf

        if self.has_thin_subsurface:
            # Reflect only the local normal coordinate for transmission.
            # This is equivalent to Cycles' flipped normal and mirrored
            # view. Negating the entire vector reverses the Oren-Nayar
            # azimuth term and puts the bright side on the wrong edge.
            sheet_wo = mi.Vector3f(wo.x, wo.y, dr.abs(wo.z))
            sheet, sheet_pdf = OrenNayarLobe.eval_pdf(
                wi, sheet_wo, attr.thin_color, attr.diffuse_roughness)
            sheet *= attr.thin_color * bump_soft
            for lobe in ('thin_reflect', 'thin_transmit'):
                value[masks[lobe]] += mi.Spectrum(sheet * weights[lobe])
                pdf[masks[lobe]] += sampling_weights[lobe] * sheet_pdf

        if self.has_alpha:
            value *= mi.Spectrum(attr.alpha)
            # Lobe's pdfs are already multiplied by alpha in the sampling weights

        return value, dr.detach(pdf)

    def _discrete_sample(self, bs, value, attr, glass_eta, wi, wh, cc_wi,
                         same_frame, weights, probabilities, selected):
        """Replace continuous evaluation by the mass of a sampled sharp event.

        The specular, metal and glass reflection lobes all reflect about the
        same corrected normal. Sum both their values and their probabilities.
        A coat with a distinct normal is a separate discrete direction.
        """
        reflected = attr.sharp & (selected.specular | selected.metallic |
                                  selected.trans_reflect)
        transmitted = attr.sharp_transmission & selected.trans_refract
        sharp = reflected | transmitted
        f0, eta = self._specular_parameters(attr)
        mu = dr.maximum(wi.z, 0.)
        specular = fresnel_generalized_schlick(mu, f0, eta)
        if self.has_thin_film:
            specular = cycles_thin_film.dielectric(mu, eta, f0, attr.thin_film, specular)
        mass = weights.specular * specular
        probability = probabilities.specular
        if self.has_metallic:
            mass += weights.metallic * fresnel_f82_tint(mu, attr.metal_color, attr.metal_tint)
            probability = probability + probabilities.metallic
        if self.has_transmission:
            # An almost-matched rough interface still samples a facet
            # normal before classifying the transmitted event as singular.
            glass = fresnel_generalized_schlick(
                dr.select(attr.sharp, mu, dr.dot(wi, wh)),
                eta_to_r0(attr.eta) * attr.spec_tint, glass_eta)
            glass = dr.select(glass_eta == 1., 0., glass)
            mass += weights.trans_reflect * glass
            probability = probability + probabilities.trans_reflect
            mass = dr.select(transmitted, weights.trans_refract * (1 - glass)
                             * attr.glass_tint, mass)
            probability = dr.select(transmitted, probabilities.trans_refract, probability)
        valid = wi.z > 0.
        if self.has_clearcoat:
            coat = selected.clearcoat & attr.sharp_coat
            sharp |= coat
            shared = same_frame & attr.sharp_coat & attr.sharp
            cc_mass = weights.clearcoat * fresnel_dielectric(cc_wi.z, attr.clearcoat_ior)
            include_base = ~coat | shared
            include_coat = coat | (reflected & shared)
            mass = (dr.select(include_base, mass, 0.)
                    + dr.select(include_coat, cc_mass, 0.))
            probability = (dr.select(include_base, probability, 0.)
                           + dr.select(include_coat, probabilities.clearcoat, 0.))
            valid = dr.select(coat, cc_wi.z > 0., valid)
        # A failed horizon test in the direction sampler leaves type zero.
        valid &= bs.sampled_type != 0
        flags = mi.BSDFFlags
        kind = dr.select(transmitted, mi.UInt32(+flags.DeltaTransmission),
                         mi.UInt32(+flags.DeltaReflection))
        bs.sampled_type = dr.select(sharp & valid, kind, bs.sampled_type)
        bs.pdf = dr.select(sharp, dr.select(valid, probability, 0.), bs.pdf)
        # _lobe_weights already included the opacity in the sampling mass.
        return dr.select(sharp, dr.select(valid, mass * attr.alpha, 0.), value)

    def _sample_impl(self, attr, ctx, si, sample1, sample2, active):
        # Avoid modifying caller's state
        active = mi.Bool(active)

        null_wi = mi.Vector3f(si.wi)

        # Unconditional mirror -- see the twin comment in `_eval_pdf_impl`. `null_wi`
        # keeps the pre-mirror direction: its z sign is the true geometric side.
        si = mi.SurfaceInteraction3f(si)
        si.wi.z = dr.abs(si.wi.z)
        glass_eta = dr.select(null_wi.z >= 0.0, attr.eta, dr.rcp(attr.eta))

        # Apply normalmap
        frame = compute_normalmap_frame(si, attr.normal, rot=attr.anisotropic_rot)
        wi = frame.to_local(si.wi)

        # Piece 3 of the bump-map correction: the glossy lobes sample in the CORRECTED
        # frame, the same one `_eval_pdf_impl` evaluates them in -- eval and sample must
        # share a frame or the returned pdf stops describing the sampling distribution.
        # `null_wi` is the pre-mirror copy, so its z carries the sign the geometric
        # normal needs. See `_valid_reflection_frame`.
        if self.bump_map_correction:
            g_frame = self._valid_reflection_frame(si, frame, null_wi.z, attr)
        else:
            g_frame = frame
        wi_g = g_frame.to_local(si.wi)

        # Sample main specular and transmission reflection distribution. `wh` (base
        # frame, from the uncorrected `wi`) feeds `_lobe_weights` exactly as eval's
        # half-vector `wh` does; `wh_g` builds the actual sampled directions.
        wh = MicrofacetLobe.sample_wh(
            wi, sample2, attr.roughness, attr.anisotropic, min_alpha=attr.min_alpha,
            axes=attr.specular_axes
        )
        wh_g = MicrofacetLobe.sample_wh(
            wi_g, sample2, attr.roughness, attr.anisotropic, min_alpha=attr.min_alpha,
            axes=attr.specular_axes
        )

        # Apply normalmap for clearcoat lobe -- corrected exactly as in eval; sample and
        # eval must share the coat frame or the pdf stops describing the distribution.
        cc_frame = compute_normalmap_frame(si, normal=attr.clearcoat_normal)
        sheen_frame = self._sheen_frame(si, attr, frame, cc_frame)
        sheen_wi = sheen_frame.to_local(si.wi) if sheen_frame is not frame else wi
        if self.bump_map_correction and self.has_clearcoat:
            cc_frame = self._valid_reflection_frame(si, cc_frame, null_wi.z, attr,
                                                    use_rot=False)
        cc_wi = cc_frame.to_local(si.wi)

        # Compute lobe weights and sample weights
        weights, sampling_weights, _ = self._lobe_weights(
            attr, ctx, wi, wh, cc_wi, glass_eta, wi_g, wh_g, sheen_wi
        )
        if self.cycles_tables:
            wh_g = dr.select(attr.sharp, mi.Vector3f(0, 0, 1), wh_g)

        # Pick lobe based on weights
        masks = dotdict()
        masks.diffuse = mi.Bool(active)
        if self.has_thin_subsurface:
            masks.thin_reflect = mi.Bool(active)
            masks.thin_transmit = mi.Bool(active)
        masks.clearcoat = mi.Bool(active) & self.has_clearcoat
        masks.metallic = mi.Bool(active)
        masks.specular = mi.Bool(active)
        masks.trans_reflect = mi.Bool(active) & self.has_transmission
        masks.trans_refract = mi.Bool(active) & self.has_transmission
        masks.sheen = mi.Bool(active) & self.has_sheen
        masks.null = mi.Bool(active) & self.has_alpha

        cum = mi.Float(0.0)
        for k, w in sampling_weights.items():
            masks[k] &= (sample1 >= cum) & (sample1 < cum + w)
            cum += w

        # BSDF sampling data-structure to fill in
        bs = dr.zeros(mi.BSDFSample3f)

        # Diffuse lobe sampling
        if True:
            b = dr.zeros(mi.BSDFSample3f)
            b.wo = frame.to_world(OrenNayarLobe.sample(sample2))
            b.sampled_component = self.components_mapping.diffuse
            b.sampled_type = +mi.BSDFFlags.DiffuseReflection
            b.eta = 1.0
            reflected = masks.diffuse
            if self.has_thin_subsurface:
                reflected = reflected | masks.thin_reflect
            bs[reflected & is_reflection(si.wi, b.wo)] = b

        if self.has_thin_subsurface:
            b = dr.zeros(mi.BSDFSample3f)
            direction = OrenNayarLobe.sample(sample2)
            direction.z = -direction.z
            b.wo = frame.to_world(direction)
            b.sampled_component = self.components_mapping.thin_transmit
            b.sampled_type = +mi.BSDFFlags.DiffuseTransmission
            b.eta = 1.
            bs[masks.thin_transmit & is_refraction(si.wi, b.wo)] = b

        # Cycles classifies microfiber as a diffuse reflection.
        if self.has_sheen:
            b = dr.zeros(mi.BSDFSample3f)
            b.wo = sheen_frame.to_world(microfiber.sample(
                sheen_wi, attr.sheen_roughness, sample2, openpbr=self.openpbr_fuzz))
            b.sampled_component = self.components_mapping.diffuse
            b.sampled_type = +mi.BSDFFlags.DiffuseReflection
            b.eta = 1.0
            bs[masks.sheen & is_reflection(si.wi, b.wo)] = b

        # Clearcoat reflection sampling
        if self.has_clearcoat:
            cc_wh = MicrofacetLobe.sample_wh(
                cc_wi, sample2, attr.clearcoat_roughness, attr.clearcoat_anisotropic,
                min_alpha=attr.min_alpha, axes=attr.coat_axes
            )
            if self.cycles_tables:
                cc_wh = dr.select(attr.sharp_coat, mi.Vector3f(0, 0, 1), cc_wh)
            b = dr.zeros(mi.BSDFSample3f)
            b.wo = cc_frame.to_world(microfacet_reflect(cc_wi, cc_wh))
            b.sampled_component = self.components_mapping.clearcoat
            if self.cycles_tables:
                b.sampled_roughness_squared = attr.coat_alpha_squared
            else:
                cc_alpha, _ = microfacet_compute_alphas(
                    attr.clearcoat_roughness, 0.0, attr.min_alpha)
                b.sampled_roughness_squared = dr.square(cc_alpha)
            b.sampled_type = +mi.BSDFFlags.GlossyReflection
            b.eta = 1.0
            bs[masks.clearcoat & is_reflection(si.wi, b.wo)] = b

        # A zero roughness sentinel asks the ray differential code to
        # assume a fully rough lobe. Match the native microfacet plugins.
        if self.cycles_tables:
            alpha_squared = attr.alpha_squared
        else:
            alpha_u, alpha_v = microfacet_compute_alphas(
                attr.roughness, attr.anisotropic, attr.min_alpha)
            alpha_squared = alpha_u * alpha_v

        # Reflection
        if self.has_specular:
            b = dr.zeros(mi.BSDFSample3f)
            b.wo = g_frame.to_world(microfacet_reflect(wi_g, wh_g))
            b.sampled_component = self.components_mapping.specular
            b.sampled_roughness_squared = alpha_squared
            b.sampled_type = +mi.BSDFFlags.GlossyReflection
            b.eta = 1.0
            valid = is_reflection(si.wi, b.wo)
            bs[(masks.specular | masks.metallic) & valid] = b

        # Transmission
        if self.has_transmission:
            # Reflection
            b = dr.zeros(mi.BSDFSample3f)
            wo_g = microfacet_reflect(wi_g, wh_g)
            b.wo = g_frame.to_world(wo_g)
            b.sampled_component = self.components_mapping.trans_reflect
            b.sampled_roughness_squared = alpha_squared
            b.sampled_type = +mi.BSDFFlags.GlossyReflection
            b.eta = 1.0
            # Reject the sampled event before evaluating the mixture. If a
            # reflection crosses the horizon, the opposite lobe could assign it
            # a positive transmission density and a spurious transport weight.
            valid = is_reflection(si.wi, b.wo) & is_reflection(wi_g, wo_g)
            bs[masks.trans_reflect & valid] = b

            # Refraction
            b = dr.zeros(mi.BSDFSample3f)
            # `glass_eta`, not a side test on `wi_g`: in the mirrored space `wi_g` is
            # ALWAYS on the front side, so a test on it can never flip -- the true
            # geometric side lives in `null_wi.z`, which `glass_eta` was built from.
            wo_g = microfacet_refract(wi_g, wh_g, glass_eta)
            b.wo = g_frame.to_world(wo_g)
            if self.cycles_tables:
                b.wo = dr.select(glass_eta == 1., -si.wi, b.wo)
            b.sampled_component = self.components_mapping.trans_refract
            b.sampled_roughness_squared = alpha_squared
            b.sampled_type = +mi.BSDFFlags.GlossyTransmission
            b.eta = mi.Float(glass_eta)
            valid = is_refraction(si.wi, b.wo) & is_refraction(wi_g, wo_g)
            bs[masks.trans_refract & valid] = b

        if self.has_alpha:
            b = dr.zeros(mi.BSDFSample3f)
            b.wo = -null_wi
            b.sampled_component = self.components_mapping.null
            b.sampled_type = +mi.BSDFFlags.Null
            b.eta = 1.0
            bs[masks.null] = b

        # Pass the exact lobe choice to the mixed evaluation. Invalid
        # directions retain a zero type and cannot launch a continuation.
        value, bs.pdf = self._eval_pdf_impl(attr, ctx, si, bs.wo, active,
                                            selected=masks, wiz0=null_wi.z)
        if self.cycles_tables:
            same_frame = dr.squared_norm(g_frame.n - cc_frame.n) == 0.
            if self.openpbr_coat:
                self._coat_underlayer(attr, weights, cc_wi.z, cc_frame.to_local(bs.wo).z)
            value = self._discrete_sample(bs, value, attr, glass_eta, wi_g, wh_g, cc_wi,
                                          same_frame, weights, sampling_weights, masks)

        if self.has_alpha:
            value[masks.null] = 1.0 - attr.alpha
            bs.pdf[masks.null] = dr.detach(sampling_weights.null)

        active &= bs.pdf > 0.0

        # Compute sampling weight
        weight = dr.select(active, value / bs.pdf, 0.0)

        # Un-mirror. `si.wi.z` is NOT the sign to restore here: it was already
        # overwritten with `dr.abs(si.wi.z)` above, so `mulsign` against it can only ever
        # multiply by +1 and this flip-back silently does nothing. `null_wi` is the
        # pre-flip copy and carries the original sign. `_eval_pdf_impl` performs the same
        # two steps in the OPPOSITE order (mulsign first, then abs), which is why eval/pdf
        # were correct while sample was not -- and why `bsdf.pdf(bs.wo)` returns 0 on
        # exactly the samples this line failed to flip. The null lobe's direction was
        # built from the un-mirrored `null_wi` and must not be flipped.
        bs.wo.z[~masks.null] = dr.mulsign(bs.wo.z, null_wi.z)

        return bs, weight

    def skin_mixture(self, si, active=True):
        if not self.owner_local_skin_layer or not self.cycles_tables or not mi.is_rgb:
            return mi.Color3f(0.), mi.Float(0.), mi.Float(0.)
        si = mi.SurfaceInteraction3f(si)
        # Cycles sets closure weights before applying its later glossy blur.
        si.min_alpha = 0.
        attr = self.fetch_attributes(si, active)
        wiz0 = mi.Float(si.wi.z)
        si.wi.z = dr.abs(si.wi.z)
        frame = compute_normalmap_frame(si, attr.normal, rot=attr.anisotropic_rot)
        glossy = (self._valid_reflection_frame(si, frame, wiz0, attr)
                  if self.bump_map_correction else frame)
        wi = frame.to_local(si.wi)
        wi_g = glossy.to_local(si.wi)
        # This full-weight scope has no transmission, coat, sheen or metal.
        # Its specular closure mass depends only on the corrected incoming angle.
        return self._lobe_weights(attr, mi.BSDFContext(), wi, wi, wi, attr.eta,
                                  wi_g, wi_g, wi, skin_mixture=True)

    def eval(self, ctx, si, wo, active=True):
        attr = self.fetch_attributes(si, active)
        return self._eval_pdf_impl(attr, ctx, si, wo, active)[0]

    def pdf(self, ctx, si, wo, active=True):
        attr = self.fetch_attributes(si, active)
        return self._eval_pdf_impl(attr, ctx, si, wo, active)[1]

    def eval_pdf(self, ctx, si, wo, active=True):
        attr = self.fetch_attributes(si, active)
        return self._eval_pdf_impl(attr, ctx, si, wo, active)

    def sample(self, ctx, si, sample1, sample2, active=True):
        attr = self.fetch_attributes(si, active)
        return self._sample_impl(attr, ctx, si, sample1, sample2, active)

    def eval_pdf_sample(self, ctx, si, wo, sample1, sample2, active=True):
        cls = type(self)
        if (cls.eval_pdf is not BlenderPrincipledBSDF.eval_pdf or
                cls.sample is not BlenderPrincipledBSDF.sample):
            value, pdf = self.eval_pdf(ctx, si, wo, active)
            bs, weight = self.sample(ctx, si, sample1, sample2, active)
            return value, pdf, bs, weight

        attr = self.fetch_attributes(si, active)
        # Direction-dependent lobe bookkeeping mutates the attribute container.
        # Start eval and sample with independent containers over the same Fields.
        value, pdf = self._eval_pdf_impl(dotdict(attr), ctx, si, wo, active)
        bs, weight = self._sample_impl(attr, ctx, si, sample1, sample2, active)
        return value, pdf, bs, weight

    def eval_null(self, si, active=True):
        # The shadow walk uses the same unscattered fraction as sample().
        if not self.has_alpha:
            return mi.Spectrum(0.0)
        t = 1.0 - dr.clip(self.alpha.eval_1(si, active), 0.0, 1.0)
        t = mi.UnpolarizedSpectrum(dr.select(active, t, 0.0))
        return mi.mueller.absorber(t) if mi.is_polarized else t

    def to_string(self):
        return (
            "Principled BSDF[\n"
            "    two_sided=%s,\n"
            "    base_color=%s,\n"
            "    transmission=%s,\n"
            "    roughness=%s,\n"
            "    anisotropic=%s,\n"
            "    eta=%s,\n"
            "    sheen=%s,\n"
            "    sheen_tint=%s,\n"
            "    sheen_roughness=%s,\n"
            "    clearcoat=%s,\n"
            "    clearcoat_roughness=%s,\n"
            "    clearcoat_ior=%s,\n"
            "    clearcoat_tint=%s,\n"
            "    clearcoat_normalmap=%s,\n"
            "    metallic=%s,\n"
            "    spec_tint=%s,\n"
            "    spec_ior_level=%s,\n"
            "    normalmap=%s,\n"
            "]"
            % (
                self.two_sided,
                self.base_color,
                self.transmission,
                self.roughness,
                self.anisotropic,
                self.eta,
                self.sheen,
                self.sheen_tint,
                self.sheen_roughness,
                self.clearcoat,
                self.clearcoat_roughness,
                self.clearcoat_ior,
                self.clearcoat_tint,
                self.clearcoat_normalmap,
                self.metallic,
                self.spec_tint,
                self.spec_ior_level,
                self.normalmap,
            )
        )


mi.register_bsdf("blender_principled", lambda props: BlenderPrincipledBSDF(props))
