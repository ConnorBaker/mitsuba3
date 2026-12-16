# Blender and OpenPBR surfaces

The paired surfaces support unpolarized JIT RGB and spectral rendering. The
examples use the paired source build with CUDA, OptiX and `cuda_ad_rgb`.
Select the variant before loading a scene. XML files that use these plugins
also need the Python environment when reloaded. Direct use of the BSDFs
does not require Blender or MaterialX.

## Load an OpenPBR material

```python
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")
paint = mi.load_dict({
    "type": "open_pbr_surface",
    "base_color": {"type": "rgb", "value": [0.38, 0.04, 0.02]},
    "base_metalness": 0.1,
    "specular_roughness": 0.35,
    "specular_ior": 1.5,
})
```

The [OpenPBR 1.1 subset](src/python/python/ad/bsdfs/openpbr.py) covers
base color, rough diffuse, GGX, F82, opacity, tangent normal maps and zero-depth
transmission. Map `specular_ior` and `specular_weight` independently.
Both reflection and refraction use the adjusted IOR. Unit IOR and zero
weight allow straight-through transmission. Bulk interiors attach to a
shape through MaterialX. Uncoated thin sheets support diffuse scattering
and two-sided emission. A smooth, fully transmitting uncoated MaterialX
sheet uses a thin dielectric with absorption on every traversal. Rough thin
glass, material dispersion, interference and custom tangents need other models.

Anisotropic base and coat GGX use the OpenPBR widths and [directional
reflection tables](src/python/python/ad/bsdfs/tables/precompute_openpbr.py).
Run that file with NumPy to regenerate them. Glass compensation and the
Schlick layer budget still use an isotropic estimate.

Choose `layer_model="openpbr_coat"` for the [OpenPBR 1.1 coat
approximation](https://academysoftwarefoundation.github.io/OpenPBR/#model/coat).
It supports opaque bases, constant coat IOR ≥ 1, anisotropic
GGX, darkening, two-way tint and substrate roughening. The albedo estimate
uses Mitsuba's diffuse Fresnel fit and the paired single-scattering GGX
tables. [Fuzz](https://academysoftwarefoundation.github.io/OpenPBR/#model/fuzz)
uses the shared volume LTC fit. Only coverage and angular reflectance dim
the substrate. Coat coverage blends the base and coat normals for fuzz.
Choose `layer_model="cycles"` for Cycles coat and fuzz attenuation.
Active layers require an explicit choice.

## Load a MaterialX document

Install the native [MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX)
Python bindings and standard libraries for the active Python version.
The paired builds use MaterialX 1.39.4–1.39.6 with OpenPBR 1.1 definitions. The optional dependency is imported when converting the file.

```python
from mitsuba.python.materialx import load_materialx

shape = {"type": "sphere"}
shape.update(load_materialx("paint.mtlx", material="Paint"))
scene = mi.load_dict({"type": "scene", "object": shape})
```

The [converter](src/python/python/materialx.py) validates a private copy
and resolves images relative to the source or an explicit `directory`. Use
`geometry="/Body/Trim", look="Day"` in place of `material="Paint"`.
Named looks apply inherited assignments first and the last matching
assignment wins. Groups use the active or default look. Geometry also
selects filename tokens and uniform filename properties. Variants and
nonexclusive stacks require separate handling.
Primary UVs support affine image placement and procedural fields. The
native library expands checkerboard, circle, ramp4, range, HSV and color
adjustment graphs. Secondary UVs and non-affine image maps fail. Choose
`uv_origin="upper_left"` if the loader already flips V. Enable the official
approximate translator with `translate_standard_surface=True`. Emission
requires a positive `luminance_scale` in radiance per nit. Bulk surfaces
emit outwards with clamped opacity. HDR inputs remain unbounded above.
Emission under an unmapped Cycles coat, sheen or native OpenPBR fuzz uses
the same angular attenuation at light samples and direct hits. Native
OpenPBR coat emission, mapped layer normals on emitters, displacement
and explicit volume shaders require separate handling.

Select `cuda_ad_spectral` before calling `load_materialx`. When exporting
from RGB for a spectral renderer, pass `reconstruct_rgb_spectra=True`.
Filtering and color math stay in linear RGB. At the final socket these
graphs become smooth reflectance or D65-modulated radiance. Direct
spectral fields keep their sampled values. Reconstruction cannot recover
metamers. The BSDF evaluates attenuation separately at each wavelength.
Surface IOR stays scalar.

For solids with positive transmission depth or full subsurface weight,
pass `scene_units_per_meter=1`
for meter coordinates or `100` for centimeters. Attach the full result to
a closed, outward-facing shape in a `volpath` scene. Untagged distances use
centimeters. The [interior](src/python/python/openpbr_volume.py) applies
constant RGB attenuation and scattering. Its color floor of 0.001 and
asymmetry limit of 0.999 follow the [Adobe reference](https://github.com/adobe/openpbr-bsdf/blob/c91aad1d1ce1693e803f039d7c92c2965c4eb013/impl/openpbr_volume_utils.h).
Zero depth keeps the tint on the surface. Spectral MaterialX interiors
support pure absorption. The adapter reconstructs transmittance before
applying the Beer–Lambert logarithm. For a measured spectrum pass a
`regular` or `irregular` field to `spectral_absorption_medium(depth,
transmittance)`. Depth is in scene units. Set surface transmission to
white and use the returned medium as the shape's interior. Colored RGB
scatter and bulk subsurface radii have no spectral interpretation here.

For a homogeneous medium with measured scattering and extinction, use
`mitsuba.python.spectral_volume.measured_scattering_medium(wavelengths_nm,
sigma_s, sigma_t, g=0.)` in `cuda_ad_spectral` with `volpathmis` and spectral
MIS enabled. Both coefficients are per scene unit. They interpolate linearly
before the albedo division. Supply a common increasing grid covering the
detector, since both vanish outside the table. A single Henyey–Greenstein
anisotropy applies to all wavelengths. Zero extinction everywhere returns
`None` so the caller can omit the interior.

`subsurface_model="van_de_hulst"` opts into the [OpenPBR albedo
fit](https://academysoftwarefoundation.github.io/OpenPBR/#model/basesubstrate/subsurface).
It assumes an index-matched boundary. Surface IOR and roughness can
change the observed color. Only uncoated dielectrics with a homogeneous
interior, unit opacity and positive RGB mean free paths are supported.
Allow enough volume and transmission bounces to cross both interfaces.

## Blender closures and tests

`blender_principled` keeps the older GGX tables by default. Set
`cycles_tables=True` for Blender 5.3.1 data, [per-hit bounds and spatial
IOR](src/python_tests/test_cycles_principled_inputs.py). Filtered widths
with `alpha_x * alpha_y <= 2e-10` produce discrete events. Refraction also
uses the discrete measure for a relative IOR within 1e-4 of one. Finite
GGX lobes retain Mitsuba's 1e-4 minimum width per axis.
`open_pbr_surface` uses the tables with constant or spatial IOR. Paired Glossy, Metallic, Glass
and Refraction use separate `blender_*` closures. `blender_thin_glass`
models an uncoated sheet with oblique absorption and internal reflections.
Polished indirect crossings require the paired path integrator's ray masks.

Set `bump_map_correction=True` on unwrapped isotropic `blender_glossy`
and `blender_metallic` to use the Cycles specular horizon correction on
smooth meshes. With either explicit value both normals face the
geometric incident side. An explicit false leaves the smooth normal
unchanged and rejects hits behind it. Curves keep their original
frames. Omitting the flag preserves legacy output.
The option is unavailable on Glass and anisotropic reflection.

For diffuse sheets, use `thin_subsurface` and `thin_subsurface_anisotropy`
with `blender_principled`, or `geometry_thin_walled=True`, `subsurface_weight`,
`subsurface_color` and `subsurface_scatter_anisotropy` with OpenPBR.
Positive anisotropy favors transmission. Neither sheet needs a medium.

CUDA AD RGB surface paths also accept an owner-local **Random Walk Skin**
closure. Set `skin_owner` to the ID of the qualified triangle shape and mark
each part of the same closed object with `local_ray_queries`. Parts split by
material share a `local_ray_group`. The path binds the Skin color field
(`entry_color`), optional normal field (`normal`), and constant `radius`,
`scale`, and `ior`. The Skin slot must be full-weight and zero-specular.
Rays leave the owner on the Cycles-style diffuse closure and retain the
ordinary path's transport and emitter budgets. This closure requires a vacuum
exterior and rejects spectral and polarized variants.

Pass a [bump Field](src/python/python/plugins/textures/bump.py) as
`bump_reference` to reproduce **Bump Only** on `blender_principled`. Set
`displacement_space` to `object` with `to_world`, or `world`. The
three taps evaluate `height`, `midlevel`, `displacement_scale` and an
optional tangent map (`displacement_normal`) or unnormalized scene vector
(`displacement_vector`). [CUDA checks](src/python_tests/test_displacement_bump.py)
cover placement, direction and independent closure normals.

Run the [Python tests](src/python_tests) for `materialx_*`, `openpbr_*`,
`mapped_frames`, `cycles_ggx`, `blender_*` and `principled_*` with
CUDA. Confirm that the optional MaterialX tests ran.

The [table notices](src/python/python/ad/bsdfs/tables/NOTICE-cycles-ggx.txt)
distinguish Apache-2.0 lookup data from BSD-3-Clause closure routines. The
[extractor](src/python/python/ad/bsdfs/tables/convert_cycles_ggx.py) checks
the original [Blender 5.3.1](https://download.blender.org/source/blender-5.3.1.tar.xz)
table hash. Existing [Principled](https://github.com/mitsuba-renderer/mitsuba3/pull/1822)
and [shader node](https://github.com/mitsuba-renderer/mitsuba3/pull/1732)
ports supply the shared sampling and Field interfaces. The native MaterialX
translator and standard definitions supply graph semantics without adding
a second shading runtime.
