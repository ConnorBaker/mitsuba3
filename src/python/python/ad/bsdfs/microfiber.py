# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-License-Identifier: Apache-2.0
"""A Dr.Jit adaptation of Cycles 5.3.1's microfiber sheen closure.

See tables/NOTICE-sheen.txt for source, attribution and data provenance.
The incident-oriented basis here is expressed in Mitsuba's local frame.
"""

from functools import lru_cache
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np


@lru_cache(maxsize=None)
def _coefficients(variant):
    # Variant switches invalidate Dr.Jit array types.
    path = Path(__file__).parent / 'tables' / 'sheen_ltc.npy'
    values = mi.Float(np.load(path, allow_pickle=False).reshape(-1))
    dr.eval(values)
    return values


def prepare():
    return _coefficients(mi.variant())


def lookup(cosine, roughness, *, openpbr=False):
    """Fetch the volume LTC fit shared by Cycles and OpenPBR.

    Cycles floors roughness and omits weak closures. OpenPBR's fuzz model
    spans [0, 1], including very small nonzero reflectances at grazing.
    """
    values = _coefficients(mi.variant())
    u = 31 * dr.clip(cosine, 0.0, 1.0)
    v = 31 * dr.clip(roughness, 0. if openpbr else 0.001, 1.0)
    i = dr.minimum(mi.UInt32(u), 30)
    j = dr.minimum(mi.UInt32(v), 30)
    fx, fy = u - mi.Float(i), v - mi.Float(j)

    def component(channel):
        k = channel * 1024 + j * 32 + i
        s = dr.lerp(dr.gather(mi.Float, values, k),
                    dr.gather(mi.Float, values, k + 1), fx)
        t = dr.lerp(dr.gather(mi.Float, values, k + 32),
                    dr.gather(mi.Float, values, k + 33), fx)
        return dr.lerp(s, t, fy)

    a, b, albedo = (component(i) for i in range(3))
    valid = ((a > 0.) & (albedo > 0.) if openpbr
             else (dr.abs(a) >= 1e-5) & (albedo >= 1e-5))
    return (dr.select(valid, a, 1.0), dr.select(valid, b, 0.0),
            dr.select(valid, albedo, 0.0))


def _orientation(wi):
    n = dr.sqrt(dr.square(wi.x) + dr.square(wi.y))
    inv = dr.rcp(dr.maximum(n, 1e-8))
    return dr.select(n > 1e-8, wi.x * inv, 1.0), dr.select(n > 1e-8, wi.y * inv, 0.0)


def eval_pdf(wi, wo, roughness, *, openpbr=False):
    a, b, albedo = lookup(wi.z, roughness, openpbr=openpbr)
    c, s = _orientation(wi)
    x, y = c * wo.x + s * wo.y, c * wo.y - s * wo.x
    length2 = dr.square(a * x + b * wo.z) + dr.square(a * y) + dr.square(wo.z)
    pdf = dr.inv_pi * dr.maximum(wo.z, 0.0) * dr.square(a / dr.maximum(length2, 1e-20))
    pdf = dr.select(albedo > 0, pdf, 0.0)
    return albedo * pdf, pdf


def sample(wi, roughness, sample2, *, openpbr=False):
    a, b, _ = lookup(wi.z, roughness, openpbr=openpbr)
    p = mi.warp.square_to_cosine_hemisphere(sample2)
    x = p.x - p.z * b
    c, s = _orientation(wi)
    return dr.normalize(mi.Vector3f(c * x - s * p.y, s * x + c * p.y, p.z * a))
