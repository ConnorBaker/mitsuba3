#pragma once

#include <mitsuba/core/properties.h>

NAMESPACE_BEGIN(mitsuba)

/// Relative projected film size at shutter opening and closing. For a fixed
/// sensor the ratio is the midpoint focal length divided by the endpoint
/// focal length. Interpolating this quantity matches interpolation of points
/// on the near plane, including the principal point shift.
template <typename Float> struct ProjectionMotion {
    using ScalarFloat = dr::scalar_t<Float>;

    ProjectionMotion(const Properties &props)
        : open(props.get<ScalarFloat>("projection_scale_open", 1.f)),
          close(props.get<ScalarFloat>("projection_scale_close", 1.f)) {
        if (!std::isfinite(open) || !std::isfinite(close) ||
            open <= 0.f || close <= 0.f)
            Throw("'projection_scale_open' and 'projection_scale_close' must "
                  "be positive and finite.");
    }

    bool enabled() const { return open != 1.f || close != 1.f; }

    Float scale(const Float &time, ScalarFloat start, ScalarFloat interval) const {
        if (!enabled() || interval == 0.f)
            return 1.f;
        Float u = dr::clip((time - start) / interval, 0.f, 1.f);
        Float end = dr::select(u < 0.5f, Float(open), Float(close));
        return dr::lerp(Float(1.f), end, dr::abs(2.f * u - 1.f));
    }

    ScalarFloat open, close;
};

NAMESPACE_END(mitsuba)
