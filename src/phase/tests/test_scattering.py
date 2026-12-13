"""Angular energy and sampling checks for the analytic aerosol and water phases."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


def interaction():
    m = mi.MediumInteraction3f()
    m.wi = [0, 0, 1]
    m.sh_frame = mi.Frame3f(m.wi)
    return mi.PhaseFunctionContext(), m


def evaluate(phase, x):
    # x = sin^2(theta/2). Reconstructing theta via acos loses the forward lobe.
    x = np.asarray(x, dtype=np.float64)
    wo = mi.Vector3f(mi.Float(2 * np.sqrt(x * (1 - x))), 0, mi.Float(2 * x - 1))
    value, pdf = phase.eval_pdf(*interaction(), wo)
    return np.array(value[0], dtype=float), np.array(pdf, dtype=float)


def samples(phase, count=65536):
    ctx, m = interaction()
    i = dr.arange(mi.UInt32, count)
    u = (mi.Float(i) + 0.5) / count
    v = (mi.Float((i * 40503) % count) + 0.5) / count
    w = (mi.Float((i * 29989) % count) + 0.5) / count
    wo, weight, pdf = phase.sample(ctx, m, u, mi.Point2f(v, w))
    value, checked = phase.eval_pdf(ctx, m, wo)
    assert dr.all(dr.isfinite(wo) & (pdf > 0), axis=None)
    assert dr.allclose(dr.squared_norm(wo), 1, atol=3e-6)
    assert dr.allclose(weight * pdf, value, rtol=4e-4, atol=2e-6)
    # Logarithmic bins have step discontinuities. A direction rounded to a
    # neighboring bin can straddle the step, but the throughput must agree.
    rel = dr.abs(checked - pdf) / pdf
    assert dr.count(rel > 2e-4)[0] <= 4
    # A single-precision z component collapses the inner lobe for
    # |g| = 0.999. Recover cosines from all three sampled components.
    direction = np.asarray(wo, dtype=np.float64)
    cosine = -direction[2] / np.linalg.norm(direction, axis=0)
    return cosine, np.array(weight[0], dtype=float)


@pytest.mark.parametrize(
    "g,alpha",
    [
        (0, 0),
        (0, 0.5),
        (0, 1),
        (0.0001, 250),
        (-0.5, 0.01),
        (0.8, 5),
        (-0.95, 500),
        (0.999, 20),
        (-0.999, 0),
    ],
)
def test_draine(variant_cuda_ad_rgb, g, alpha):
    p = mi.load_dict({"type": "draine", "g": g, "alpha": alpha})
    assert p.component_count() == 1
    # Integrate on a grid dense near both poles. Compare the energy and
    # the first angular moment against an independent host quadrature.
    tail = np.geomspace(1e-12, 0.5, 16385)
    x = np.concatenate(([0], tail, 1 - tail[-2::-1], [1]))
    x = (x[1:] + x[:-1]) / 2
    g = float(np.float32(g))
    mu = 1 - 2 * x
    z = 1 + alpha * (1 + 2 * g * g) / 3
    ref = (
        (1 - g * g)
        * (1 + alpha * mu**2)
        / (4 * np.pi * z * (1 + g * g - 2 * g * mu) ** 1.5)
    )
    yi, q = evaluate(p, x)
    # A cosine rounded to -1 loses the transverse component of the
    # direction only if the forward vector was reconstructed naively.
    np.testing.assert_allclose(yi, ref, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(q, yi, rtol=1e-6)
    mass = yi * 4 * np.pi * np.diff(np.concatenate(([0], tail, 1 - tail[-2::-1], [1])))
    assert mass.sum() == pytest.approx(1, abs=1e-5)
    cos, weight = samples(p)
    np.testing.assert_allclose(weight, 1)
    assert np.mean(cos) == pytest.approx(mass @ mu, abs=8e-5)
    assert np.mean(cos**2) == pytest.approx(mass @ mu**2, abs=8e-5)
    # More than the first two moments, check the complete sampled CDF.
    z = np.searchsorted(np.sort(-cos), -mu, side="right") / len(cos)
    np.testing.assert_allclose(z, mass.cumsum() - mass * 0.5, atol=6e-4)


@pytest.mark.parametrize(
    "ior,b",
    [
        (1.33, 0.1),
        (1.05, 0.0183),
        (1.001, 0.499),
        (1.001, 0.001),
        (1.33, 0.01),
        (1 + np.sqrt(2 / 3), 0.2),
        (2, 0.3),
    ],
)
def test_fournier_forand(variant_cuda_ad_rgb, ior, b):
    p = mi.load_dict({"type": "fournier_forand", "ior": float(ior), "backscatter": b})
    assert p.component_count() == 1
    edges = np.r_[0.0, np.exp2(np.arange(-44 * 1024, 1) / 1024)]
    x = (edges[1:] + edges[:-1]) / 2
    target, proposal = evaluate(p, x)
    assert np.isfinite(target).all() and (target > 0).all()
    # Integrate the proposal and the returned phase separately. Their
    # ratio, not the proposal alone, determines the transport weight.
    for y in (target, proposal):
        assert (4 * np.pi * y @ np.diff(edges)) == pytest.approx(1.0, abs=4e-5)
    assert np.amax(target / proposal) < 1.15
    back = 4 * np.pi * (target * (x > 0.5)) @ np.diff(edges)
    assert back == pytest.approx(b, abs=4e-6)
    cos, weight = samples(p)
    assert np.mean(weight) == pytest.approx(1.0, abs=3e-4)
    assert np.mean((cos < 0) * weight) == pytest.approx(b, abs=2e-4)


def test_phase_limits(variant_cuda_ad_rgb):
    # Include both poles, the removable delta=1 singularity and masked lanes.
    t = 3 * (1.5 - 1) ** 2 / 4
    p = mi.load_dict({"type": "fournier_forand", "ior": 1.5})
    y, q = evaluate(p, [0, t - 1e-6, t, t + 1e-6, 1])
    assert np.all(np.isfinite(y + q)) and np.all(q > 0)
    np.testing.assert_allclose(y[1:4], y[2], rtol=3e-5)
    for cfg in [{"type": "draine", "alpha": 0.8}, {"type": "fournier_forand"}]:
        p = mi.load_dict(cfg)
        ctx, m = interaction()
        _, w, q = p.sample(ctx, m, 0.0, [0.0, 0.0], False)
        y, pdf = p.eval_pdf(ctx, m, [0, 0, -1], False)
        assert dr.all(w == 0) and dr.all(q == 0) and dr.all(y == 0) and dr.all(pdf == 0)
    for cfg in [
        {"type": "draine", "g": 1.0},
        {"type": "draine", "alpha": -0.1},
        {"type": "fournier_forand", "ior": 1.0},
        {"type": "fournier_forand", "backscatter": 0.0},
    ]:
        with pytest.raises(RuntimeError):
            mi.load_dict(cfg)


def test_droplet_mixture(variant_cuda_ad_rgb):
    # Weight belongs to the second phase. Changing the dictionary traversal
    # order silently reverses the forward peak.
    a = {"type": "hg", "g": 0.91}
    b = {"type": "draine", "g": 0.45, "alpha": 12.0}
    p = mi.load_dict({"type": "blendphase", "phase1": a, "phase2": b, "weight": 0.3})
    x = [0.0001, 0.1, 0.35, 0.95]
    ya = evaluate(mi.load_dict(a), x)[0]
    yb = evaluate(mi.load_dict(b), x)[0]
    np.testing.assert_allclose(evaluate(p, x)[0], 0.7 * ya + 0.3 * yb, rtol=1e-5)
    samples(p)


def _check_spectral():
    for kind in ("draine", "fournier_forand"):
        p = mi.load_dict({"type": kind})
        ctx, m = interaction()
        wo, weight, pdf = p.sample(ctx, m, 0.6, [0.1, 0.25])
        y, q = p.eval_pdf(ctx, m, wo)
        assert dr.allclose(weight * pdf, y, rtol=2e-5) and dr.allclose(q, pdf)
        assert dr.all(q > 0)


def test_phase_spectral(variant_cuda_ad_spectral):
    _check_spectral()


def test_phase_polarized(variant_cuda_ad_spectral_polarized):
    _check_spectral()


def test_droplet_rayleigh_limit(variant_cuda_ad_rgb):
    mixture = mi.load_dict(
        {
            "type": "blendphase",
            "phase1": {"type": "isotropic"},
            "phase2": {"type": "rayleigh"},
            "weight": 0.252977,
        }
    )
    assert mixture.component_count() == 2
    assert mixture.flags(1) == int(mi.PhaseFunctionFlags.Anisotropic)
