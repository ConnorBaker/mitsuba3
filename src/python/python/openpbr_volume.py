"""Homogeneous interior of a solid OpenPBR transmission layer.

OpenPBR 1.1, Transmission, and Adobe's OpenPBR 1.1.1 implementation
(impl/openpbr_volume_utils.h) specify an RGB extinction color, a
scattering coefficient per transmission depth and a gray shift to avoid
negative absorption. The scale here is in inverse Mitsuba scene units.
"""

import math


def _rgb(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f'OpenPBR {name} must be a constant RGB triple.')
    if not all(isinstance(x, (int, float)) and 0. <= x <= 1. for x in value):
        raise ValueError(f'OpenPBR {name} components must be in [0, 1].')
    return value


def _spectrum(rgb):
    if rgb[0] == rgb[1] == rgb[2]:
        return float(rgb[0])
    return {'type': 'rgb', 'value': list(rgb)}


def transmission_medium(depth, color, scatter=(0., 0., 0.), anisotropy=0.):
    """Return a Mitsuba homogeneous medium or None for a clear interior.

    ``depth`` is the positive distance in *scene units*. The exit and
    entrance BSDFs must use white transmission when the tint is carried
    by this volume. Follow the Adobe implementation's 0.001 channel floor
    and bound the HG asymmetry away from its singular endpoints.
    """
    if not isinstance(depth, (int, float)) or not math.isfinite(depth) or depth <= 0.:
        raise ValueError('OpenPBR transmission_depth must be a positive constant.')
    color = _rgb(color, 'transmission_color')
    scatter = _rgb(scatter, 'transmission_scatter')
    if not isinstance(anisotropy, (int, float)) or not -1. <= anisotropy <= 1.:
        raise ValueError('OpenPBR transmission_scatter_anisotropy must be a constant in [-1, 1].')

    # Work in optical depth until the final scale. A gray shift preserves
    # channel ratios in the Beer-Lambert transmittance. Per-channel clamps
    # would change the color of the transmitted light.
    extinction = [-math.log(max(.001, x)) for x in color]
    shift = max(0., max(s - t for s, t in zip(scatter, extinction)))
    extinction = [t + shift for t in extinction]
    peak = max(extinction)
    if not peak:
        return None
    scale = peak / depth
    if not 1.17549435e-38 <= scale <= 3.40282346e38:
        raise ValueError('OpenPBR extinction is outside the finite float32 scale range.')
    result = {
        'type': 'homogeneous', 'scale': scale,
        'sigma_t': _spectrum([t / peak for t in extinction]),
        'albedo': _spectrum([min(1., s / t) if t else 0.
                             for s, t in zip(scatter, extinction)]),
    }
    if any(scatter) and anisotropy:
        result['phase'] = {'type': 'hg', 'g': max(-.999, min(.999, anisotropy))}
    return result
