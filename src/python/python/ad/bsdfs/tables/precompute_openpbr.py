"""Generate the OpenPBR GGX albedos with NumPy only.

Run this file directly to replace the two adjacent .npy files. All data
come from deterministic quadrature of the height-correlated Smith model.
The spherical-cap change of variables follows Dupuy and Benyoub, 2023,
https://arxiv.org/abs/2306.05044. See also the OpenPBR anisotropy formula
https://academysoftwarefoundation.github.io/OpenPBR/#openpbr-anisotropy-formula
"""

from pathlib import Path

import numpy as np


NR, NA, NM = 21, 13, 25


def _energy(ax2, ay2, m, c, count=96):
    # V is the incident direction stretched by the GGX axes and normalized.
    # m = V.z, c = cos(phi_V)^2. The normalized visible normal is parallel
    # to H = A (V + S) for A = diag(ax,ay,1) and a uniform spherical cap S.
    # Use a quadratic substitution in S.z to resolve nearly smooth lobes.
    u = ((np.arange(count) + .5) / count)[:, None]
    phi = (2. * np.pi) * u.T
    z = (1. + m) * u**2 - m
    s = np.sqrt(1. - z**2)
    vx, vy = np.sqrt((1. - m**2) * np.array([c, 1. - c]))
    hx, hy, hz = vx + s * np.cos(phi), vy + s * np.sin(phi), m + z
    length2 = hx**2 + hy**2 + hz**2

    result = np.empty(ax2.size)
    for i in range(0, ax2.size, 32):
        batch = slice(i, i + 32)
        x, y = ax2[batch, None, None], ay2[batch, None, None]
        # O = A * reflect(wi, normalize(H)) / length(A * wi)
        k = length2 / (x * hx**2 + y * hy**2 + hz**2)
        ox, oy = k * x * hx - vx, k * y * hy - vy
        oz = k * hz - m
        # The VNDF estimator reduces to G2(wi,wo) / G1(wi) above the horizon.
        length = np.sqrt(ox**2 + oy**2 + oz**2)
        oz = np.maximum(oz, 0.)
        value = (1. + m) * oz / (oz + m * length)
        result[batch] = np.mean(2. * u * value, axis=(-2, -1))
    return result


def _directional(ax2, ay2, nm):
    table = np.zeros((nm, ax2.size, 4))
    table[0, :, 0] = 1.  # Grazing limit.
    for i, p in enumerate(np.linspace(0., 1., nm)[1:], 1):
        m = p**2 / (p**2 + (1. - p)**2)
        # Fit a cubic in w = cos(2 phi_V) through w = -1, -.5, .5, 1.
        f0, f1, f2, f3 = (_energy(ax2, ay2, m, c) for c in (0., .25, .75, 1.))
        even, odd = .5 * (f3 + f0), .5 * (f3 - f0)
        b2 = (4. / 3.) * (even - .5 * (f1 + f2))
        b3 = (4. / 3.) * (odd - (f2 - f1))
        table[i] = np.stack((even - b2, odd - b3, b2, b3), axis=-1)
    return table


def _average(ax2, ay2, table, count=64):
    # Cosine-weighted average over the upper hemisphere. Reflecting either
    # horizontal axis leaves the integral invariant.
    u = (np.arange(count) + .5) / count
    mu2 = u[:, None]
    x = (1. - mu2) * np.cos(.5 * np.pi * u)**2
    y = (1. - mu2) - x
    result = np.empty(ax2.size)
    for i, (xx, yy) in enumerate(zip(ax2, ay2)):
        s, t = x * xx, y * yy
        m = np.sqrt(mu2 / (mu2 + s + t))
        w = (s - t) / np.maximum(s + t, 1e-30)
        k = (len(table) - 1) * np.sqrt(m) / (np.sqrt(m) + np.sqrt(1. - m))
        j = np.minimum(k.astype(int), len(table) - 2)
        lo, hi = table[j, i], table[j + 1, i]
        b0, b1, b2, b3 = np.moveaxis(lo + (hi - lo) * (k - j)[..., None], -1, 0)
        result[i] = np.clip(((b3 * w + b2) * w + b1) * w + b0, 0., 1.).mean()
    return result


def generate(nr=NR, na=NA, nm=NM):
    r, a = np.meshgrid(np.linspace(0., 1., nr), np.linspace(0., 1., na))
    x = 2. * r**4 / (1. + (1. - a)**2)
    y = x * (1. - a)**2
    table = _directional(x.ravel(), y.ravel(), nm)
    avg = _average(x.ravel(), y.ravel(), table)
    return (table.reshape(nm, na, nr, 4).astype('<f4'),
            avg.reshape(na, nr).astype('<f4'))


if __name__ == '__main__':
    for name, data in zip(('E', 'Eavg'), generate()):
        if not np.isfinite(data).all():
            raise ValueError(f'Invalid {name} table')
        np.save(Path(__file__).with_name(f'openpbr_ggx_{name}.npy'), data)
