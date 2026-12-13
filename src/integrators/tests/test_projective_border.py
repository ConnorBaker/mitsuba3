"""Projective gradients in absolute film coordinates with clipped crops."""

import math
from types import SimpleNamespace

import drjit as dr
import pytest

import mitsuba as mi


def film_dict(size=8, offset=4, border=True):
    return {
        "type": "hdrfilm",
        "width": 16,
        "height": 16,
        "crop_width": size,
        "crop_height": size,
        "crop_offset_x": offset,
        "crop_offset_y": offset,
        "sample_border": border,
        "rfilter": {"type": "gaussian", "stddev": 0.5},
    }


@pytest.mark.parametrize("border", [True, False])
def test_projective_border_clip(variants_all_backends_once, border):
    """The frustum extends by a filter radius in pixels at either crop edge."""
    camera = mi.load_dict({
        "type": "perspective",
        "film": film_dict(border=border),
        "principal_point_offset_x": 0.05,
        "principal_point_offset_y": -0.025,
        "pixel_aspect_ratio": 1.2,
        "near_clip": 0.2,
        "far_clip": 10.0,
    })
    extent = camera.film().rfilter().border_size()
    assert extent >= 1
    it = dr.zeros(mi.Interaction3f)
    for x, y, visible in (
        (1.25, 2.75, True),
        (-0.25, 3, border),
        (7.0, 8.25, border),
        (8 + extent + 0.25, 3, False),
        (4, -extent - 0.25, False),
    ):
        ray, _ = camera.sample_ray(0, 0, [x / 8, y / 8], [0.5, 0.5])
        for z in (0.1, 2.0, 12.0, -1.0, 0.0):
            it.p = ray.d * (z / ray.d.z)
            ds, weight = camera.sample_direction(it, mi.Point2f(0))
            assert dr.all(dr.isfinite(ds.uv), axis=None)
            valid = visible and z == 2.0
            assert dr.allclose(ds.pdf, 1 if valid else 0)
            if valid:
                assert dr.allclose(ds.uv, mi.Point2f(x, y), atol=1e-5)
                assert dr.all(mi.unpolarized_spectrum(weight) > 0, axis=None)
            else:
                assert dr.allclose(weight, 0)


def test_projective_primary_crop_gradient(variant_cuda_ad_rgb):
    """Equal seeded wavefronts give equal derivatives on overlapping pixels."""
    import numpy as np

    transform = mi.ScalarTransform4f
    border = mi.load_dict(film_dict()).rfilter().border_size()
    common_area = math.gcd(16 + 2 * border, 8 + 2 * border) ** 2

    def gradient(size, offset):
        # The independent sampler uses one stream per lane. Exchange the
        # padded areas so that the two wavefront sizes and streams agree.
        spp = (24 - size + 2 * border) ** 2 // common_area
        scene = mi.load_dict({
            "type": "scene",
            "integrator": {"type": "direct_projective", "sppc": 0, "sppi": 0},
            "sensor": {
                "type": "perspective",
                "fov": 90,
                "film": film_dict(size, offset),
                "sampler": {"type": "independent"},
                "to_world": transform().look_at(
                    origin=[0, 0, 1], target=[0, 0, 0], up=[0, 1, 0]
                ),
            },
            "disk": {
                "type": "disk",
                "emitter": {"type": "area", "radiance": 1},
            },
        })
        params = mi.traverse(scene)
        dx = mi.Float(0)
        dr.enable_grad(dx)
        # Projected radius 4.24 pixels. Both horizontal extrema lie just
        # outside the crop and still affect the first and last columns.
        params["disk.to_world"] = mi.Transform4f().translate([dx, 0, 0]).scale(0.53)
        params.update()
        image = mi.render(scene, params, seed=17, spp=1, seed_grad=42, spp_grad=spp)
        dr.forward(dx)
        return np.asarray(dr.grad(image)).copy()

    full = gradient(16, 0)[4:12, 4:12]
    cropped = gradient(8, 4)
    assert np.max(np.abs(full[:, [0, -1]])) > 0.1
    np.testing.assert_allclose(cropped, full, atol=2e-3, rtol=3e-3)


def test_projective_indirect_splat(variant_cuda_ad_rgb):
    """A known guiding integrand isolates the indirect estimator's units."""
    import numpy as np

    sensor = mi.load_dict({"type": "perspective", "film": film_dict(6, 9)})
    integrator = mi.load_dict({"type": "direct_projective"})
    sampler, spp = integrator.prepare(sensor, seed=9, spp=8, aovs=[])
    ones = dr.full(mi.Float, 1, sampler.wavefront_size())
    integrator.proj_detail.guiding_distr = SimpleNamespace(
        sample=lambda sampler: (None, ones)
    )
    integrator.proj_detail.eval_indirect_integrand = (
        lambda *args, **kwargs: (
            mi.Spectrum(ones),
            dr.zeros(mi.Ray3f).wavelengths,
            mi.Point2f(3, 3),
        )
    )
    result = integrator.render_indirect_silhouette(None, sensor, sampler, spp)
    # All filter taps are inside the crop. Unit density and a unit
    # integrand yield the crop's pixel area after normalization.
    np.testing.assert_allclose(np.asarray(result).sum(axis=(0, 1)), 36, rtol=1e-4)
