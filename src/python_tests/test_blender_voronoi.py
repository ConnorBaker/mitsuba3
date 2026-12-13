"""CUDA checks for signed lattice hashes, rolling minima and fractional detail."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


# A negative coordinate and non-integral octaves expose both permutation
# and interpolation errors. Reference from Cycles 5.3.1 kernel/svm/voronoi.h.
POINT = [-0.951229835224213, 3.8368721751197326, 3.04457730496022, 1.6186692853305757]
CASES = [
    (
        1,
        "F1",
        "EUCLIDEAN",
        False,
        {
            "distance": 0.352451622,
            "color": [0.88488692, 0.573693931, 0.990881085],
            "w": 1.44244349,
        },
    ),
    (
        1,
        "SMOOTH_F1",
        "EUCLIDEAN",
        True,
        {
            "distance": 0.355044544,
            "color": [0.766278625, 0.491098106, 0.842332423],
            "w": 1.49394524,
        },
    ),
    (1, "N_SPHERE_RADIUS", "EUCLIDEAN", False, {"radius": 0.454422891}),
    (
        2,
        "F1",
        "EUCLIDEAN",
        True,
        {
            "distance": 0.164149344,
            "color": [0.56352222, 0.48013252, 0.558275938],
            "position": [-0.990795493, 3.78246403, 0.0],
        },
    ),
    (
        2,
        "F2",
        "MANHATTAN",
        True,
        {
            "distance": 0.269506544,
            "color": [0.754076719, 0.299418986, 0.696767151],
            "position": [-0.654892921, 3.77615619, 0.0],
        },
    ),
    (
        2,
        "SMOOTH_F1",
        "CHEBYCHEV",
        True,
        {
            "distance": 0.21568808,
            "color": [0.563386261, 0.479714215, 0.557774782],
            "position": [-0.990877151, 3.78256512, 0.0],
        },
    ),
    (2, "N_SPHERE_RADIUS", "EUCLIDEAN", False, {"radius": 0.299841076}),
    (
        3,
        "F2",
        "MINKOWSKI",
        False,
        {
            "distance": 0.862208724,
            "color": [0.522299647, 0.0749034211, 0.0628272071],
            "position": [-1.23885012, 4.03745174, 3.03141356],
        },
    ),
    (3, "DISTANCE_TO_EDGE", "EUCLIDEAN", False, {"distance": 0.0818287134}),
    (3, "DISTANCE_TO_EDGE", "EUCLIDEAN", True, {"distance": 0.199460536}),
    (
        4,
        "F1",
        "MINKOWSKI",
        True,
        {
            "distance": 0.414892495,
            "color": [0.301812083, 0.576546311, 0.498942912],
            "position": [-1.05978644, 3.71796823, 2.99772429],
            "w": 1.42049003,
        },
    ),
    (
        4,
        "SMOOTH_F1",
        "EUCLIDEAN",
        True,
        {
            "distance": 0.379908323,
            "color": [0.343267143, 0.438514858, 0.416802287],
            "position": [-1.00516737, 3.68467355, 3.0027287],
            "w": 1.5119946,
        },
    ),
    (4, "N_SPHERE_RADIUS", "EUCLIDEAN", False, {"radius": 0.349182636}),
]


@pytest.mark.parametrize("dim,kind,metric,fractal,ref", CASES)
def test_voronoi(variant_cuda_ad_rgb, dim, kind, metric, fractal, ref):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f(*POINT[:3])
    common = {
        "type": "blender_voronoi",
        "dimensions": dim,
        "feature": kind,
        "metric": metric,
        "vector": {"type": "blender_geometry", "channel": "Position"},
        "w": POINT[3],
        "scale": 1.75 if fractal else 2.0,
        "detail": 1.375 if fractal else 0.0,
        "smoothness": 0.8 if fractal else 0.6,
        "randomness": 0.62 if fractal else 1.0,
        "roughness": 0.42,
        "exponent": 1.75 if fractal else 1.25,
        "normalize": fractal,
    }
    for channel, expected in ref.items():
        field = mi.load_dict({**common, "channel": channel})
        y = np.asarray(field.eval_3(si, True)).reshape(3)
        np.testing.assert_allclose(y, expected, atol=3e-6, rtol=2e-5)
        if channel not in ("color", "position"):
            assert dr.allclose(field.eval_1(si, True), expected, atol=3e-6)


def test_deterministic_lattice_and_zero_scale(variant_cuda_ad_rgb):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f([0.25, 0.5, -0.25], [0.25, 0.25, -0.25], [0.0, 0.0, 0.0])
    base = {
        "type": "blender_voronoi",
        "dimensions": 2,
        "scale": 1.0,
        "randomness": 0.0,
        "vector": {"type": "blender_geometry", "channel": "Position"},
    }

    def values(**attrs):
        return np.array(mi.load_dict({**base, **attrs}).eval_3(si, True))

    np.testing.assert_allclose(values(feature="N_SPHERE_RADIUS", channel="radius"), 0.5)
    np.testing.assert_allclose(
        values(feature="DISTANCE_TO_EDGE")[0], [0.25, 0.0, 0.25], atol=1e-6
    )
    # Resolve the exact tie in favor of the first offset visited by Cycles.
    np.testing.assert_allclose(values(channel="position"), 0.0)
    np.testing.assert_allclose(
        values(feature="SMOOTH_F1", smoothness=0.0), values(), atol=1e-6
    )
    np.testing.assert_allclose(
        values(channel="position", scale=0.0, randomness=0.9), 0.0
    )


@pytest.mark.parametrize(
    "options",
    [
        {"dimensions": 5},
        {"dimensions": 2, "channel": "w"},
        {"feature": "DISTANCE_TO_EDGE", "channel": "color"},
        {"metric": "MINKOWSKI", "exponent": 0.0},
        {"feature": "DISTANCE_TO_EDGE", "detail": 0.5, "lacunarity": 0.0},
        {"channel": "position", "detail": 1.0, "lacunarity": 0.0},
        {"metric": "unknown"},
    ],
)
def test_invalid_voronoi(variant_cuda_ad_rgb, options):
    with pytest.raises(RuntimeError):
        mi.load_dict({"type": "blender_voronoi", **options})


def test_voronoi_in_path_tracing(variant_cuda_ad_rgb):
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
                        "type": "blender_voronoi",
                        "dimensions": 3,
                        "feature": "F1",
                        "channel": "color",
                        "detail": 1.375,
                        "normalize": True,
                    },
                },
            },
        }
    )
    out = np.asarray(mi.render(scene, seed=37, spp=8))
    assert np.isfinite(out).all() and np.min(out) >= 0.0 and np.std(out) > 0.05
