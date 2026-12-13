# SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
# SPDX-FileCopyrightText: 2011-2026 Blender Foundation
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
"""Three-order Airy interference for the Cycles 5.3.1 dielectric Fresnel.

See tables/NOTICE-cycles-ggx.txt for source and table provenance. Film
thickness is in nm. All three IORs are real. Conductors need complex phases.
"""

from functools import lru_cache
import math
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np


_REC709 = (3.2409699, -1.5373832, -.4986108,
           -.9692436, 1.8759675, .0415551,
           .0556301, -.2039770, 1.0569715)
CUTOFF = .1


@lru_cache(maxsize=16)
def _coefficients(variant, matrix):
    # ShaderManager::compute_thin_film_table, normalized by the DC
    # component after conversion to the scene's linear working space.
    path = Path(__file__).parent / 'tables' / 'cycles53_thin_film_cmf.npy'
    xyz = np.load(path, allow_pickle=False)
    transform = np.asarray(matrix, dtype=np.float32).reshape(3, 3)
    rgb = xyz[:, :3] @ transform.T
    if not np.isfinite(rgb).all() or np.any(np.abs(rgb[0]) < 1.e-8):
        raise ValueError('Invalid thin_film_xyz_to_rgb normalization.')
    # Real amplitudes make the imaginary sensitivity irrelevant here.
    table = mi.Float(np.ascontiguousarray((rgb / rgb[0]).T).reshape(-1))
    dr.eval(table)
    return table


def prepare(props):
    matrix = _REC709
    if 'thin_film_xyz_to_rgb' in props:
        matrix = tuple(float(v) for v in props['thin_film_xyz_to_rgb'].split(','))
        if len(matrix) != 9 or not all(math.isfinite(v) for v in matrix):
            raise ValueError('thin_film_xyz_to_rgb requires nine finite matrix entries.')
    return _coefficients(mi.variant(), matrix)


def _sensitivity(table, path):
    # Cycles lookup_table_read() uses the endpoints as sample centers.
    x = 511. * dr.clip(path * (2. * math.pi / 60000.), 0., 1.)
    i = dr.minimum(mi.UInt32(x), 510)
    f = x - mi.Float(i)

    def channel(offset):
        a = dr.gather(mi.Float, table, i + offset)
        b = dr.gather(mi.Float, table, i + offset + 1)
        return dr.lerp(a, b, f)

    return mi.Spectrum(channel(0), channel(512), channel(1024))


def _interface(mu, ratio):
    """Return signed perpendicular and parallel amplitudes, cosine and TIR."""
    d = dr.square(ratio) - (1. - dr.square(mu))
    transmitted = dr.safe_sqrt(d) / ratio
    s = (mu - ratio * transmitted) / dr.maximum(mu + ratio * transmitted, 1.e-16)
    p = (ratio * mu - transmitted) / dr.maximum(ratio * mu + transmitted, 1.e-16)
    return s, p, transmitted, d <= 0.


def dielectric(cosine, eta, f0, film, ordinary):
    """Return the same directional RGB for layering, eval and delta sampling."""
    thickness, ior, table = film
    t = dr.clip(thickness, 0., 1.)
    # Blend a sub-nanometre layer towards the ambient IOR.
    ior = dr.lerp(1., dr.maximum(ior, 1.e-5), dr.square(t) * (3. - 2. * t))
    s12, p12, mu, tir12 = _interface(dr.minimum(dr.abs(cosine), 1.), ior)
    s23, p23, _, tir23 = _interface(mu, eta / ior)
    path = 2. * ior * thickness * mu
    c1, c2, c3 = (_sensitivity(table, m * path) for m in (1., 2., 3.))

    def airy(r12, r23):
        # Combining real phase signs with sqrt(R12 * R23) avoids
        # complex arithmetic and preserves the Brewster-angle sign.
        product = -r12 * r23
        r = dr.square(r12)
        trans = 1. - r
        rs = dr.square(trans * r23) / dr.maximum(1. - dr.square(product), 1.e-16)
        terms = product * (c1 + product * (c2 + product * c3))
        return (rs + r) + 2. * (rs - trans) * terms

    reflection = dr.clip(.5 * (airy(s12, s23) + airy(p12, p23)), 0., 1.)
    reflection = dr.select(tir12 | tir23, 1., reflection)
    # Cycles scales the film's result per channel for artist-tinted F0.
    real = dr.square((eta - 1.) / (eta + 1.))
    weight = dr.clip((1. - reflection) / dr.maximum(1. - real, 1.e-16), 0., 1.)
    scale = dr.lerp(1., f0 / dr.maximum(real, 1.e-5), weight)
    reflection *= dr.select(real > 1.e-5, scale, 1.)
    return dr.select(thickness > CUTOFF, reflection, ordinary)
