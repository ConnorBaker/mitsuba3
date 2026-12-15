"""Homogeneous interiors of solid OpenPBR dielectric slabs.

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


def _homogeneous(extinction, albedo, anisotropy):
    # The color plugin expects reflectance-sized values. Factor out the
    # maximum coefficient and retain physical units in the scalar scale.
    scale = max(extinction)
    if not 1.17549435e-38 <= scale <= 3.40282346e38:
        raise ValueError('OpenPBR extinction is outside the finite float32 scale range.')
    result = {
        'type': 'homogeneous', 'scale': scale,
        'sigma_t': _spectrum([t / scale for t in extinction]),
        'albedo': _spectrum(albedo),
    }
    if any(albedo) and anisotropy:
        result['phase'] = {'type': 'hg', 'g': anisotropy}
    return result


def _asymmetry(value, name):
    if not isinstance(value, (int, float)) or not -1. <= value <= 1.:
        raise ValueError(f'OpenPBR {name} must be a constant in [-1, 1].')
    return max(-.999, min(.999, value))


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
    g = _asymmetry(anisotropy, 'transmission_scatter_anisotropy')

    # Work in optical depth until the final scale. A gray shift preserves
    # channel ratios in the Beer-Lambert transmittance. Per-channel clamps
    # would change the color of the transmitted light.
    extinction = [-math.log(max(.001, x)) for x in color]
    shift = max(0., max(s - t for s, t in zip(scatter, extinction)))
    extinction = [t + shift for t in extinction]
    if not any(extinction):
        return None
    albedo = [min(1., s / t) if t else 0. for s, t in zip(scatter, extinction)]
    return _homogeneous([t / depth for t in extinction], albedo, g)


def spectral_absorption_medium(depth, transmittance):
    """Lower a constant transmittance spectrum to a pure-absorption interior.

    The field is sampled before the Beer–Lambert logarithm. A scalar is
    achromatic. An RGB triple is reconstructed as transmittance by Mitsuba,
    while a regular or irregular spectrum supplies its measured samples.
    The depth is in scene units and interface transmission is white.
    """
    if isinstance(transmittance, dict):
        if transmittance.get('type') not in ('regular', 'irregular'):
            raise ValueError('OpenPBR spectral transmittance requires a uniform sampled spectrum.')
        color = transmittance
    else:
        if isinstance(transmittance, (int, float)):
            transmittance = (transmittance,) * 3
        red, green, blue = _rgb(transmittance, 'spectral transmittance')
        if red == green == blue:
            return transmission_medium(depth, transmittance)
        color = _spectrum(transmittance)

    if not isinstance(depth, (int, float)) or not math.isfinite(depth) or depth <= 0.:
        raise ValueError('OpenPBR transmission_depth must be a positive constant.')
    # Normalize by the largest optical depth after the existing 0.001 floor.
    scale = math.log(1000.0) / depth
    if not 1.17549435e-38 <= scale <= 3.40282346e38:
        raise ValueError('OpenPBR extinction is outside the finite float32 scale range.')
    return {
        'type': 'homogeneous', 'scale': scale, 'albedo': 0.,
        'sigma_t': {'type': 'constvolume', 'value': {
            'type': 'math', 'in0': color,
            'expr': '-log(clip(in[0], 0.001, 1.0)) / log(1000.0)',
        }},
    }


def subsurface_medium(radius, radius_scale, color, anisotropy=0.):
    """Full-weight OpenPBR 1.1 subsurface slab, van de Hulst approximation.

    The radius is in scene units. RGB mean free paths do not depend on
    anisotropy. The input color is the observed multiple-scattering albedo.
    The published fit assumes an index-matched boundary, so changes in
    surface Fresnel or roughness can change the observed diffuse color.
    """
    if not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0.:
        raise ValueError('OpenPBR subsurface_radius must be a positive constant.')
    scale = _rgb(radius_scale, 'subsurface_radius_scale')
    color = _rgb(color, 'subsurface_color')
    g = _asymmetry(anisotropy, 'subsurface_scatter_anisotropy')
    distance = [radius * x for x in scale]
    if not all(distance):
        raise ValueError('OpenPBR subsurface_radius_scale requires positive mean free paths.')

    def single_albedo(c):
        # Rationalize the smaller root of
        # c = (1 - s) (1 - 0.139 s) / (1 + 1.17 s).
        # This preserves black and white at the endpoints, even at high
        # anisotropy where rounding the inverse coefficients is amplified.
        b = 1.139 + 1.17 * c
        s = 2. * (1. - c) / (b + math.sqrt(b * b - .556 * (1. - c)))
        return max(0., min(1., (1. - s * s) / (1. - g * s * s)))

    return _homogeneous([1. / d for d in distance], [single_albedo(c) for c in color], g)
