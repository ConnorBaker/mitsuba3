# SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
"""GGX lookup conventions and compensation from Blender 5.3.1.

See tables/NOTICE-cycles-ggx.txt for provenance. The lookups use the
endpoint-inclusive grid of Cycles' kernel/util/lookup_table.h. The
vertical coordinate is sqrt(cosine), unlike the older paired tables.
"""

import drjit as dr
import mitsuba as mi

from .tables import fetch_table


def _table(name):
    # Avoid the quantized interpolation weights of hardware texture units.
    return fetch_table('cycles53_ggx_' + name, use_accel=False)


def prepare(*, glass=False, schlick=False):
    """Return shared textures so frozen renders can traverse their storage."""
    names = ['E', 'Eavg']
    if glass:
        names.extend(('glass_E', 'glass_Eavg', 'glass_inv_E', 'glass_inv_Eavg'))
    if schlick:
        names.append('gen_schlick_ior_s')
    return tuple(_table(name) for name in names)


def _read(name, *indices):
    # Dr.Jit addresses texel centers at (k + .5)/size. The source tables
    # put grid point k at k/(size-1).
    point = [(31. * dr.clip(x, 0., 1.) + .5) / 32. for x in indices]
    return _table(name).eval(point)[0]


def _z(eta):
    return dr.sqrt(dr.abs((eta - 1.) / (eta + 1.)))


def _scale(energy, energy_avg, fresnel_avg):
    # One Fresnel factor already belongs to the single-scatter lobe.
    f = dr.clip(fresnel_avg, 0., 1.)
    k = f * energy_avg / (1. - f * (1. - energy_avg))
    return 1. + k * ((1. - energy) / energy)


def reflection_energy(roughness, cosine):
    """Directional albedo of a single-scattering GGX lobe with unit Fresnel."""
    return _read('E', roughness, dr.safe_sqrt(cosine))


def reflection(roughness, cosine, fresnel_avg):
    """Return the energy multiplier and directional albedo of an untinted lobe."""
    e = reflection_energy(roughness, cosine)
    avg = _read('Eavg', roughness)
    return _scale(e, avg, fresnel_avg), e


def transmission(roughness, cosine, eta, fresnel_avg):
    """Use the incident-side relative IOR to choose the dielectric table."""
    y, z = dr.safe_sqrt(cosine), _z(eta)
    e = dr.select(eta < 1.,
                  _read('glass_inv_E', roughness, y, z),
                  _read('glass_E', roughness, y, z))
    avg = dr.select(eta < 1.,
                    _read('glass_inv_Eavg', roughness, z),
                    _read('glass_Eavg', roughness, z))
    return _scale(e, avg, fresnel_avg)


def schlick(roughness, cosine, eta, f0):
    """Directional generalized-Schlick reflectance with a dielectric exponent."""
    s = _read('gen_schlick_ior_s', roughness, dr.safe_sqrt(cosine), _z(eta))
    return dr.lerp(f0, mi.Spectrum(1.), s)
