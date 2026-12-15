# SPDX-License-Identifier: Apache-2.0
# Includes the Cycles normal correction used by blender_principled.py.
"""Cycles 5.3.1 coverage and angular terms shared by BSDFs and emission."""

import drjit as dr
import mitsuba as mi

from . import cycles_ggx


def sheen_transmission(weight, tint, energy):
    """Use Cycles' neutral attenuation in RGB and per-wavelength attenuation in spectral."""
    albedo = tint if mi.is_spectral else dr.max(tint)
    return dr.clip(1. - weight * energy * albedo, 0., 1.)


def coat_albedo(roughness, mu, eta):
    f0 = dr.square((eta - 1.) / (eta + 1.))
    estimate = cycles_ggx.schlick(roughness, mu, eta, mi.Spectrum(f0))
    return dr.select(eta > 1., estimate, 0.)


def coat_transmission(weight, tint, eta, mu, albedo):
    """bsdf_coat_setup followed by closure_layering_weight, per channel.

    Absorption and reflection act on the SAME covered part of the surface.
    Apply the tint through both passes at the incident refracted angle.
    """
    depth = eta * dr.rsqrt(dr.maximum(dr.square(eta) - (1. - dr.square(mu)), 1e-16))
    covered = dr.power(tint, depth) * (1. - albedo)
    return dr.clip(1. - weight * (1. - covered), 0., 1.)


def valid_reflection_normal(n, ng, wi):
    """Cycles' specular horizon correction with Ng on the incident side."""
    r = 2.0 * dr.dot(n, wi) * n - wi
    iz = dr.dot(wi, ng)
    threshold = dr.minimum(0.9 * iz, 0.01)
    need = dr.dot(ng, r) < threshold

    # X: the component of N orthogonal to Ng, with N itself as the degenerate
    # fallback (`safe_normalize_fallback`).
    x_raw = n - dr.dot(n, ng) * ng
    x_len2 = dr.squared_norm(x_raw)
    x = dr.select(x_len2 > 0.0, x_raw * dr.rsqrt(dr.maximum(x_len2, 1e-30)), n)

    ix = dr.dot(wi, x)
    a = dr.maximum(dr.square(ix) + dr.square(iz), 1e-20)
    b = 2.0 * (a + iz * threshold)
    c = dr.square(threshold + iz)
    disc = dr.safe_sqrt(dr.square(b) - 4.0 * a * c)
    nz2 = dr.select(ix < 0.0, 0.25 * (b + disc) / a, 0.25 * (b - disc) / a)
    nx = dr.safe_sqrt(1.0 - nz2)
    nz = dr.safe_sqrt(nz2)
    n_new = nx * x + nz * ng

    return dr.normalize(dr.select(need, n_new, n))
