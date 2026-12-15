"""GGX albedos in the OpenPBR roughness and anisotropy parameterization."""

import drjit as dr

from . import cycles_ggx
from .tables.precompute import fetch_table
from .tables.precompute_openpbr import NR, NA, NM


def _directional():
    return fetch_table('openpbr_ggx_E', use_accel=False, channels=4)


def _average():
    return fetch_table('openpbr_ggx_Eavg', use_accel=False)


def prepare():
    """Load Dr.Jit textures outside any symbolic recording."""
    return _directional(), _average()


def _texel(x, size):
    return ((size - 1) * dr.clip(x, 0., 1.) + .5) / size


def _coordinates(axes):
    ax, ay = axes
    r = dr.safe_sqrt(dr.safe_sqrt(.5 * (dr.square(ax) + dr.square(ay))))
    a = 1. - ay / dr.maximum(ax, 1e-30)
    return _texel(r, NR), _texel(a, NA)


def reflection_energy(axes, wi):
    """Directional albedo with unit Fresnel and height-correlated masking."""
    # Map the view through the same stretching as in the visible-normal
    # sampler. This resolves very narrow lobes even at grazing angles.
    s, t = dr.square(axes[0] * wi.x), dr.square(axes[1] * wi.y)
    mu = dr.maximum(wi.z, 0.)
    h = dr.safe_sqrt(dr.square(mu) + s + t)
    # sqrt(m) / (sqrt(m) + sqrt(1-m)), m = mu / h. Rationalize h - mu
    # for views near the pole. The direction there is azimuth independent.
    u = dr.safe_sqrt(mu)
    v = dr.safe_sqrt((s + t) / dr.maximum(h + mu, 1e-30))
    p = u / dr.maximum(u + v, 1e-30)
    w = (s - t) / dr.maximum(s + t, 1e-30)
    x, y = _coordinates(axes)
    b0, b1, b2, b3 = _directional().eval([x, y, _texel(p, NM)])
    return dr.clip(((b3 * w + b2) * w + b1) * w + b0, .05, 1.)


def reflection(axes, wi, fresnel_avg):
    e = reflection_energy(axes, wi)
    avg = _average().eval(list(_coordinates(axes)))[0]
    return cycles_ggx._scale(e, avg, fresnel_avg), e
