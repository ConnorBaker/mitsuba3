"""Homogeneous media from measured spectral absorption and scattering."""

import math
from ctypes import c_float


def measured_scattering_medium(wavelengths_nm, sigma_s, sigma_t, g=0.):
    """Build a homogeneous medium from a common wavelength grid.

    Coefficients are inverse scene units. Both spectra are linearly
    interpolated and have zero extinction and scattering outside their
    sampled support, so the grid should cover the detector's wavelengths.
    The Henyey–Greenstein anisotropy is constant across wavelengths.
    """
    if any(isinstance(values, (str, bytes)) for values in (wavelengths_nm, sigma_s, sigma_t)):
        raise ValueError('Measured medium knots and coefficients must be numeric sequences.')
    # The irregular spectrum and HG phase use float32 on CUDA. Do not
    # accept knots that collapse or a phase that becomes singular there.
    wavelengths = tuple(c_float(float(w)).value for w in wavelengths_nm)
    g = c_float(float(g)).value
    scattering = tuple(map(float, sigma_s))
    extinction = tuple(map(float, sigma_t))
    if len(wavelengths) < 2 or len(wavelengths) != len(scattering) or len(wavelengths) != len(extinction):
        raise ValueError('Measured medium spectra must share at least two wavelength knots.')
    if not all(math.isfinite(w) and w > 0. for w in wavelengths) or any(
            a >= b for a, b in zip(wavelengths, wavelengths[1:])):
        raise ValueError('Measured medium wavelengths must be positive, finite, and increasing.')
    if not all(0. <= s <= t and math.isfinite(t) for s, t in zip(scattering, extinction)):
        raise ValueError('Measured medium coefficients must satisfy 0 <= sigma_s <= sigma_t at each knot.')
    if not -1. < g < 1.:
        raise ValueError('Measured medium g must be a constant in (-1, 1).')

    scale = max(extinction)
    if scale == 0.:
        return None
    if not 1.17549435e-38 <= scale <= 3.40282346e38:
        raise ValueError('Measured medium extinction is outside the finite float32 scale range.')
    wavelengths_string = ' '.join(map(str, wavelengths))

    def spectrum(values):
        return {'type': 'irregular', 'wavelengths': wavelengths_string,
                'values': ' '.join(str(value / scale) for value in values)}

    normalized_extinction = spectrum(extinction)
    result = {'type': 'homogeneous', 'scale': scale,
              'sigma_t': {'type': 'constvolume', 'value': normalized_extinction},
              'albedo': 0.}
    if any(scattering):
        # Both coefficients are zero when extinction is zero. Divide after
        # interpolating the coefficients, since albedo is a ratio.
        result['albedo'] = {'type': 'constvolume', 'value': {
            'type': 'math', 'in0': spectrum(scattering), 'in1': normalized_extinction,
            'expr': 'in[0] / (in[1] > 0 ? in[1] : 1.0)',
        }}
        if g:
            result['phase'] = {'type': 'hg', 'g': g}
    return result
