"""Spectral reconstruction boundaries for Blender scene-linear sRGB graphs.

Blender's color operations use three channels. Apply spectral upsampling
once at the output of the graph. Keep native spectral fields outside this
wrapper. Many spectra can produce a given RGB value.
"""

import drjit as dr
import mitsuba as mi
from ...fields.common import _rgb_reflectance
from ._base import TextureBase


class BlenderRGBSpectrum(TextureBase):
    """Apply measured additive primary spectra, or the default RGB reconstruction."""

    def __init__(self, props, *, emitter=True):
        super().__init__(props)
        self.color = props.get_unbounded_texture("color")
        self.emitter = emitter
        if self.color.out_type() == mi.FieldValueType.Array3:
            raise ValueError(
                "A Blender RGB graph or scalar is required for spectral reconstruction."
            )
        self.primaries = {}
        keys = ('primary_r', 'primary_g', 'primary_b')
        if any(k in props for k in keys):
            if not (mi.is_spectral and emitter and all(k in props for k in keys)):
                raise ValueError("Three primaries require a spectral RGB emitter.")
            for key in keys:
                curve = props.get(key)
                if (not isinstance(curve, mi.Field)
                        or curve.out_type() != mi.FieldValueType.Spectrum
                        or curve.is_spatially_varying()):
                    raise ValueError(f"{key} must be a spatially uniform spectrum.")
                self.primaries[key] = curve
        elif mi.is_spectral and emitter:
            self.d65 = mi.Field.D65()

    def out_type(self):
        return mi.FieldValueType.Spectrum if mi.is_spectral else mi.FieldValueType.Color3

    def out_dim(self):
        return dr.size_v(mi.UnpolarizedSpectrum) if mi.is_spectral else 3

    def traverse(self, cb):
        cb.put("color", self.color, +mi.ParamFlags.Differentiable)
        for key, curve in self.primaries.items():
            cb.put(key, curve, +mi.ParamFlags.Differentiable)

    def eval_color3(self, si, active=True):
        if self.primaries:
            raise ValueError("Measured primary emission provides sampled radiance through eval().")
        return self.color.eval_3(si, active)

    def eval_3(self, si, active=True):
        return self.eval_color3(si, active)

    def eval_1(self, si, active=True):
        if self.primaries:
            return dr.mean(self.eval_spec(si, active))
        return mi.luminance(self.eval_3(si, active))

    def eval_spec(self, si, active=True):
        if self.primaries:
            # Scene-linear drive per channel, including the graph's own
            # Strength and coverage. No illuminant or RGB upsampling.
            drive = self.color.eval_3(si, active)
            return sum(drive[i] * curve.eval(si, active)
                       for i, curve in enumerate(self.primaries.values()))
        rgb = self.eval_3(si, active)
        if not self.emitter:
            return _rgb_reflectance(mi, rgb, si.wavelengths)
        # Same unbounded normalization as src/spectra/d65.cpp.
        rgb = dr.maximum(rgb, 0.0)
        factor = 2.0 * dr.max(rgb)
        factor = dr.select(factor == 0.0, 1.0, factor)
        coeff = mi.srgb_model_fetch(rgb / factor)
        value = mi.srgb_model_eval(coeff, si.wavelengths)
        return self.d65.eval(si, active) * (value * factor)

    def sample_spectrum(self, si, sample, active=True):
        if not mi.is_spectral:
            return si.wavelengths, self.eval_3(si, active)
        copy = mi.SurfaceInteraction3f(si)
        width = mi.MI_CIE_MAX - mi.MI_CIE_MIN
        copy.wavelengths = mi.MI_CIE_MIN + width * sample
        return copy.wavelengths, self.eval_spec(copy, active) * width

    def pdf_spectrum(self, si, active=True):
        valid = (si.wavelengths >= mi.MI_CIE_MIN) & (si.wavelengths <= mi.MI_CIE_MAX)
        return dr.select(valid & active, 1.0 / (mi.MI_CIE_MAX - mi.MI_CIE_MIN), 0.0)

    def is_spatially_varying(self):
        return self.color.is_spatially_varying()

    def mean(self):
        if self.primaries:
            # A scalar drive average loses channel response and coverage.
            # The optional Field statistic is unavailable for this graph.
            raise NotImplementedError("Measured primary emission has no scalar drive mean.")
        return self.color.mean()

    def to_string(self):
        return f"BlenderRGBSpectrum[emitter={self.emitter}, color={self.color}]"


mi.register_field("blender_rgb_radiance", lambda props: BlenderRGBSpectrum(props))
mi.register_field(
    "blender_rgb_reflectance", lambda props: BlenderRGBSpectrum(props, emitter=False)
)
