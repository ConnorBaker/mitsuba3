"""Initial media on sensor rays and their replay."""

import math

import drjit as dr
import numpy as np

import mitsuba as mi


def _scene():
    camera = {
        "type": "orthographic",
        "to_world": mi.ScalarTransform4f().look_at(
            origin=[0, 0, 1], target=[0, 0, 0], up=[0, 1, 0]
        ).scale([0.25, 0.25, 1]),
        "film": {"type": "hdrfilm", "width": 4, "height": 4, "rfilter": {"type": "box"}},
    }
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "prbvolpath", "max_depth": 1},
        "fog": {
            **camera,
            "medium": {"type": "homogeneous", "sigma_t": 1.0, "albedo": 0.0},
        },
        "vacuum": camera,
        "light": {"type": "rectangle", "emitter": {"type": "area", "radiance": 1.0}},
    })
    params = mi.traverse(scene)
    key = "fog.medium.sigma_t.value.value"
    dr.enable_grad(params[key])
    params.update()
    cameras = {s.id(): s for s in scene.sensors()}
    return scene, params, key, cameras["fog"], cameras["vacuum"]


def test_sensor_medium_rays(variants_vec_backends_once_rgb):
    """Only the selected sensor references the medium, including an external one."""
    scene, params, key, fog, vacuum = _scene()
    # A deliberately loose majorant requires null-scattering handling.
    grid = {
        "type": "gridvolume",
        "grid": mi.VolumeGrid(np.ones((4, 4, 4, 1), dtype=np.float32)),
        "max_value": 4.0,
        "to_world": mi.ScalarTransform4f().translate([-1, -1, -1]).scale(3),
    }
    external = mi.load_dict({
        "type": "perspective",
        "medium": {"type": "heterogeneous", "sigma_t": grid, "albedo": 0.0},
    })
    integrator = scene.integrator()
    n = 8192
    ray = mi.Ray3f([0, 0, 1], [0, 0, -1])
    ray.time = dr.full(mi.Float, 0, n)
    for sensor in (fog, external, vacuum):
        sampler = mi.load_dict({"type": "independent"})
        sampler.seed(17, n)
        kwargs = integrator._sensor_sample_kwargs(sensor)
        with dr.suspend_grad():
            value, _, _, state = integrator.sample(
                dr.ADMode.Primal, scene, sampler.clone(), ray,
                None, None, mi.Bool(True), **kwargs
            )
            if sensor is fog:
                integrator.sample(
                    dr.ADMode.Backward, scene, sampler, ray,
                    mi.Spectrum(1 / (3 * n)), state, mi.Bool(True), **kwargs
                )

        if sensor is vacuum:
            assert dr.allclose(value, 1)
        else:
            assert dr.allclose(dr.mean(value[0]), math.exp(-1), atol=0.03)
        if sensor is fog:
            # Replay uses the very same samples. At unit optical depth
            # d exp(-sigma_t) / d sigma_t equals minus the transmission.
            assert dr.allclose(dr.grad(params[key]), -dr.mean(value[0]), atol=1e-3)


def test_sensor_medium_per_lane(variants_vec_backends_once_rgb):
    """A direct sampler may mix starting media in one wavefront."""
    scene, _, _, fog, _ = _scene()
    n = 8192
    sampler = mi.load_dict({"type": "independent"})
    sampler.seed(17, n)
    ray = mi.Ray3f([0, 0, 1], [0, 0, -1])
    in_medium = dr.arange(mi.UInt32, n) % 2 == 0
    medium = dr.select(in_medium, mi.MediumPtr(fog.get_medium()), dr.zeros(mi.MediumPtr))
    with dr.suspend_grad():
        value, _, _, _ = scene.integrator().sample(
            dr.ADMode.Primal, scene, sampler, ray, None, None,
            mi.Bool(True), medium=medium
        )
    assert dr.all(dr.select(in_medium, True, value[0] == 1))
    mean = dr.mean(dr.select(in_medium, 2 * value[0], 0))
    assert dr.allclose(mean, math.exp(-1), atol=0.03)


def test_sensor_medium_image_gradient(variant_cuda_ad_rgb):
    """The public rendering API selects the medium in primal and replay passes."""
    scene, params, key, fog, vacuum = _scene()
    ray, _ = fog.sample_ray(0, 0, [0.5, 0.5], [0.5, 0.5])
    distance = float((-ray.o.z / ray.d.z)[0])
    expected = math.exp(-distance)
    image = mi.render(
        scene, params, sensor=fog, spp=512, spp_grad=512, seed=19, seed_grad=23
    )
    mean = dr.mean(image)
    dr.backward(mean)
    assert dr.allclose(mean, expected, atol=0.03)
    assert dr.allclose(dr.grad(params[key]), -distance * expected, atol=0.03)
    assert dr.allclose(mi.render(scene, sensor=vacuum, spp=4, seed=19), 1)


def test_unmodified_ad_sample_signature(variant_cuda_ad_rgb):
    """A custom AD integrator can retain the documented fixed signature."""
    from mitsuba.python.ad.integrators.common import ADIntegrator

    class BareIntegrator(ADIntegrator):
        def sample(self, mode, scene, sampler, ray, depth, δL, δaovs, state_in, active):
            return mi.Spectrum(1), mi.Bool(True), [], None

    scene, _, _, fog, _ = _scene()
    integrator = BareIntegrator(mi.Properties())
    assert dr.allclose(integrator.render(scene, sensor=fog, spp=4), 1)
