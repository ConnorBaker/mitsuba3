# Blender and OpenPBR surfaces

This branch adds Python plugins for unpolarized JIT RGB rendering. The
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

The implementation maps an [OpenPBR 1.1](https://academysoftwarefoundation.github.io/OpenPBR/)
surface subset onto this renderer's rough diffuse, GGX and F82 lobes. It
uses the OpenPBR dielectric IOR contrast and anisotropy parameterizations.
Base weight, base color, diffuse roughness, metalness, specular weight and
color, transmission weight and color, and opacity may vary over the mesh.
Use a positive constant specular IOR. Refractive transmission requires
a non-unit IOR, a positive constant specular weight and zero volume depth.
Base and coat can each use an encoded tangent-space normal map.

Set `layer_model="cycles"` explicitly to use Cycles' coat and fuzz
attenuation. Custom coat darkening, coat anisotropy, custom tangent inputs,
subsurface transport, dispersion, thin film and OpenPBR thin-walled geometry
are outside this implementation. Check the [input mapping and validation
code](src/python/python/ad/bsdfs/openpbr.py) when extending a material.
These choices can give different radiance from another OpenPBR renderer.

## Load a MaterialX document

Install the native [MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX)
Python bindings and standard libraries for the active Python version.
The tested definitions are from MaterialX 1.39.4 and include the OpenPBR
1.1 NodeDef. The optional dependency is imported when converting the file.

```python
from mitsuba.python.materialx import load_materialx

shape = {"type": "sphere"}
shape.update(load_materialx("paint.mtlx", material="Paint"))
scene = mi.load_dict({"type": "scene", "object": shape})
```

The [converter](src/python/python/materialx.py) accepts a filename or an
`mx.Document`. It validates a private copy with the native library and
returns a BSDF dictionary plus an area emitter for an emissive material.
Choose a material by name when several are present. Files resolve relative
to the document or to an explicit `directory`. Keep those files accessible
when loading the returned dictionary.

* **Translation** uses the official approximate Standard Surface translator
  only with `translate_standard_surface=True`. Check the translated material.
  Unsupported active ports raise a conversion error.
* **Emission** requires a positive scene-specific `luminance_scale` in units
  of radiance per nit. Opacity scales emission. Coat and fuzz attenuation of
  emission, displacement and participating media need separate handling.
* **Images** use primary UVs. The library expands standard `place2d` and
  `tiledimage` graphs. The converter supports affine placement, equal
  addressing on both axes (periodic, mirror or clamp), closest or linear
  filtering, linear data and selected sRGB encodings. Choose
  `uv_origin="upper_left"` only when the mesh loader already flips V.
  The default follows the MaterialX lower-left convention.
* **Normals** use `normalmap` with a scalar or constant two-axis scale.
  Use raw vector data and the geometry's default tangent frame. Degenerate
  tangent directions use an orthogonal basis.
* **Math** includes arithmetic, mix, clamp, invert, selected conversions,
  channel extraction, dot products and comparisons. Arbitrary custom
  implementations and multi-output connections require additional mappings.

## Blender closures

| Plugin | Behavior |
| --- | --- |
| `blender_principled` | Set `cycles_tables=True` for Blender 5.3.1 GGX energy data, side-aware glass lookup and colored Specular Tint. The default preserves the earlier table path. `open_pbr_surface` enables the new tables by default. |
| `blender_glossy` | Constant-color reflectance with signed anisotropy and rotation in turns. |
| `blender_metallic` | F82 base color and edge tint, or `fresnel="conductor"` with unbounded RGB IOR and extinction. |
| `blender_glass` | Side-aware Fresnel splitting with the Blender transmission convention, color on both events and optional multiscatter energy compensation. |
| `blender_refraction` | Transmission-only GGX or Beckmann interface. An index-matched interface still spends a transmission bounce. |
| `blender_thin_glass` | Uncoated Principled sheet. Oblique absorption and internal reflections set the two event weights. Smooth camera transmission has unit relative IOR. Tagged indirect rays use a null crossing for polished transmission. |

Thin-wall behavior depends on the ray masks supplied by the paired path
integrators. The Blender exporter handles mixed metal, opaque and cutout
weights around this closure and guards against unsupported layers.
Strongly perturbed grazing normals, restricted caustics and spectral effects
can differ from Cycles.

## Verification and sources

With the paired Python environment and CUDA available, run the focused
tests from the repository root. Confirm that the MaterialX tests ran when
validating document conversion.

```bash
python3 -m pytest src/python_tests/test_{openpbr_surface,materialx_surface,materialx_examples,materialx_uv,materialx_normal,mapped_frames}.py
python3 -m pytest src/python_tests/test_{cycles_ggx,blender_reflection,blender_glass,blender_thin_glass,blender_refraction,principled_rough_glass}.py
```

These tests include sampling-density consistency, internal reflection
series, both interface directions, energy-table addressing and rejection of
unsupported inputs. The [table notices](src/python/python/ad/bsdfs/tables/NOTICE-cycles-ggx.txt)
distinguish Apache-2.0 lookup data from BSD-3-Clause closure routines. The
[extractor](src/python/python/ad/bsdfs/tables/convert_cycles_ggx.py) checks
the original [Blender 5.3.1](https://download.blender.org/source/blender-5.3.1.tar.xz)
table hash. Existing [Principled](https://github.com/mitsuba-renderer/mitsuba3/pull/1822)
and [shader node](https://github.com/mitsuba-renderer/mitsuba3/pull/1732)
ports supply the shared sampling and Field interfaces. The native MaterialX
translator and standard definitions supply graph semantics without adding
a second shading runtime.
