"""Gabor phase and magnitude controls from Blender 5.3.1 SVM."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


POINTS = [
    [-1.8462844591520466, 1.0699474863944278, -1.182838744341189],
    [-0.8823483047845073, -2.3987832441518977, -2.9937801815993925],
    [-2.5883146163499555, -1.0055205109245153, -1.5849175606824075],
]
CONTROLS = [
    (
        {
            "dimensions": 2,
            "scale": 5.0,
            "frequency": 2.0,
            "anisotropy": 0.0,
            "orientation": 0.78539816339,
        },
        [
            [0.725694716, 0.738291681, 0.452613592],
            [0.517192066, 0.597461224, 0.0598186553],
            [0.448183447, 0.380745888, 0.152150348],
        ],
    ),
    (
        {
            "dimensions": 2,
            "scale": -1.75,
            "frequency": 0.0,
            "anisotropy": 0.625,
            "orientation": -2.4375,
        },
        [
            [0.500222743, 0.500410974, 0.172517881],
            [0.499783993, 0.000131481138, 0.523028791],
            [0.500017822, 0.999917269, 0.0686230734],
        ],
    ),
    (
        {
            "dimensions": 2,
            "scale": 0.875,
            "frequency": 11.75,
            "anisotropy": 0.625,
            "orientation": 2.25,
        },
        [
            [0.507012963, 0.995271087, 0.472124964],
            [0.402155668, 0.341688246, 0.233352497],
            [0.61703223, 0.561583996, 0.620268881],
        ],
    ),
    (
        {
            "dimensions": 2,
            "scale": 5.0,
            "frequency": 2.0,
            "anisotropy": 1.0,
            "orientation": 0.78539816339,
        },
        [
            [0.6248312, 0.596885026, 0.436595112],
            [0.472670943, 0.041866973, 0.210195616],
            [0.289383411, 0.346523732, 0.512660265],
        ],
    ),
    (
        {
            "dimensions": 3,
            "scale": 0.875,
            "frequency": 11.75,
            "anisotropy": 0.0,
            "orientation": [1.0, -0.25, -0.125],
        },
        [
            [0.541614294, 0.678731084, 0.092332162],
            [0.591197371, 0.83289057, 0.210274458],
            [0.473041981, 0.024179779, 0.35625273],
        ],
    ),
    (
        {
            "dimensions": 3,
            "scale": 5.0,
            "frequency": 2.0,
            "anisotropy": 0.625,
            "orientation": [1.0, 1.0, 0.0],
        },
        [
            [0.464029223, 0.0437743403, 0.264892638],
            [0.542430997, 0.824539363, 0.0951030254],
            [0.536186576, 0.966319501, 0.344560325],
        ],
    ),
    (
        {
            "dimensions": 3,
            "scale": 2.5,
            "frequency": 0.625,
            "anisotropy": 0.625,
            "orientation": [-0.125, 0.5, 0.75],
        },
        [
            [0.560976148, 0.597908199, 0.211318508],
            [0.422553211, 0.088285543, 0.29408291],
            [0.410875201, 0.3827461, 0.265304506],
        ],
    ),
    (
        {
            "dimensions": 3,
            "scale": -1.75,
            "frequency": 0.0,
            "anisotropy": 1.0,
            "orientation": [-0.5, -0.25, 0.625],
        },
        [
            [0.499789804, 0.498291492, 0.0391608588],
            [0.49983111, 0.150472552, 0.000416653696],
            [0.50014174, 0.501395881, 0.0323187448],
        ],
    ),
]


@pytest.mark.parametrize("attrs, reference", CONTROLS)
def test_phasors(variant_cuda_ad_rgb, attrs, reference):
    si = dr.zeros(mi.SurfaceInteraction3f, len(POINTS))
    si.p = mi.Point3f(*np.asarray(POINTS, dtype=np.float32).T.copy())
    base = {
        "type": "blender_gabor",
        "vector": {"type": "blender_geometry", "channel": "Position"},
        **attrs,
    }
    if attrs["dimensions"] == 3:
        base["orientation"] = {"type": "rgb", "value": attrs["orientation"]}
    values = []
    for key in ("value", "phase", "intensity"):
        tex = mi.load_dict({**base, "channel": key})
        v = np.asarray(tex.eval_1(si, True))
        np.testing.assert_allclose(
            np.asarray(tex.eval_3(si, True)), np.tile(v, (3, 1)), atol=2.0e-6
        )
        values.append(v)
    value, phase, intensity = values
    np.testing.assert_allclose(
        value, 0.5 - 0.5 * intensity * np.sin(2 * np.pi * phase), atol=2.0e-6
    )
    np.testing.assert_allclose(np.stack(values, axis=1), reference, atol=3.0e-5)


@pytest.mark.parametrize(
    "direction", [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]]
)
def test_pole(variant_cuda_ad_rgb, direction):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f([0.0, 0.2], [0.4, -0.1])
    f = mi.load_dict(
        {
            "type": "blender_gabor",
            "dimensions": 3,
            "orientation": {"type": "rgb", "value": direction},
            "anisotropy": 0.5,
        }
    )
    assert dr.all(dr.isfinite(f.eval_1(si, True)))


@pytest.mark.parametrize(
    "config", [{"channel": "color"}, {"dimensions": 1}, {"dimensions": 4}]
)
def test_invalid(variant_cuda_ad_rgb, config):
    with pytest.raises(RuntimeError):
        mi.load_dict({"type": "blender_gabor", **config})


def test_gabor_in_path_tracing(variant_cuda_ad_rgb):
    # Exercise the inner cell loop under OptiX and integrator masking.
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path", "max_depth": 2},
            "sensor": {
                "type": "perspective",
                "to_world": mi.ScalarTransform4f.look_at(
                    origin=[0, 0, 4], target=[0, 0, 0], up=[0, 1, 0]
                ),
                "film": {"type": "hdrfilm", "width": 16, "height": 16},
            },
            "light": {"type": "constant"},
            "shape": {
                "type": "rectangle",
                "bsdf": {
                    "type": "diffuse",
                    "reflectance": {
                        "type": "blender_gabor",
                        "dimensions": 3,
                        "frequency": 1.7,
                        "channel": "value",
                        "anisotropy": 0.23,
                        "normalize": True,
                    },
                },
            },
        }
    )
    out = np.asarray(mi.render(scene, seed=37, spp=8))
    assert np.isfinite(out).all() and np.min(out) >= 0.0 and np.std(out) > 0.05
