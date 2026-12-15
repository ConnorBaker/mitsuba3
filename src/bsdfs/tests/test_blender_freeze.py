import drjit as dr
import mitsuba as mi
import pytest


@pytest.mark.parametrize("material", [
    dict(type="blender_principled", transmission=0.4, sheen=0.3, cycles_tables=True),
    dict(type="blender_principled", transmission=0.4, sheen=0.3),
    dict(type="open_pbr_surface", layer_model="openpbr_coat", fuzz_weight=0.2,
         specular_roughness_anisotropy=0.4),
    dict(type="blender_metallic"),
    dict(type="blender_glass", distribution="multi_ggx"),
    dict(type="blender_thin_glass"),
])
def test_frozen_material(variants_vec_rgb, material):
    """A frozen render must find shared lookup data through its material."""
    scene = mi.load_dict({
        "type": "scene",
        "sensor": {
            "type": "perspective",
            "film": {"type": "hdrfilm", "width": 32, "height": 24},
            "sampler": {"type": "independent", "sample_count": 4},
        },
        "integrator": {"type": "path", "max_depth": 3},
        "emitter": {"type": "constant"},
        "shape": {"type": "sphere", "center": [0, 0, 3], "bsdf": material},
    })

    def render(scene, seed):
        return mi.render(scene, seed=seed, spp=4)

    frozen = dr.freeze(render)
    for seed in [7, 31]:
        value = dr.opaque(mi.UInt32, seed)
        result = frozen(scene, value)
        assert dr.allclose(result, render(scene, value), atol=1e-5)
    assert frozen.n_recordings == 1
