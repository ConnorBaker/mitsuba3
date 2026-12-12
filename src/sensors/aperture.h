#pragma once

#include <mitsuba/core/properties.h>
#include <mitsuba/core/warp.h>

NAMESPACE_BEGIN(mitsuba)

/// Uniform samples on a unit disk or regular polygon with horizontal squeeze.
/// The radius and focal distance are kept on the camera for parameter updates.
template <typename Float> struct CameraAperture {
    using ScalarFloat = dr::scalar_t<Float>;
    using Point2f = Point<Float, 2>;

    CameraAperture(const Properties &props)
        : blades(props.get<int>("aperture_blades", 0)),
          rotation(props.get<ScalarFloat>("aperture_rotation", 0.f)),
          ratio(props.get<ScalarFloat>("aperture_ratio", 1.f)) {
        if (blades != 0 && blades < 3)
            Throw("'aperture_blades' must be 0 (circular) or at least 3.");
        if (!std::isfinite(rotation))
            Throw("'aperture_rotation' must be finite.");
        if (!std::isfinite(ratio) || ratio <= 0.f)
            Throw("'aperture_ratio' must be finite and greater than zero.");
    }

    static void validate_lens(const Float &aperture_radius,
                              const Float &focus_distance) {
        if (dr::width(aperture_radius) != 1 || dr::width(focus_distance) != 1)
            Throw("'aperture_radius' and 'focus_distance' must be scalar.");
        ScalarFloat radius = dr::slice(aperture_radius),
                    focus = dr::slice(focus_distance);
        if (!std::isfinite(radius) || radius <= 0.f)
            Throw("'aperture_radius' must stay positive with depth of field enabled.");
        if (!std::isfinite(focus) || focus <= 0.f)
            Throw("'focus_distance' must be finite and greater than zero.");
    }

    Point2f sample(const Point2f &sample) const {
        Point2f p;
        if (blades == 0) {
            // Preserve the established circular warp and sample ordering.
            p = warp::square_to_uniform_disk_concentric(sample);
        } else {
            // Partition the aperture into equal-area triangles. Use the
            // residual coordinate to choose a point along the outer edge,
            // then scale the edge by sqrt(v) for uniform area sampling.
            ScalarFloat half = dr::Pi<ScalarFloat> / ScalarFloat(blades);
            Float u = sample.x() * ScalarFloat(blades), sector = dr::floor(u),
                  radius = dr::sqrt(sample.y()), x = radius * std::cos(half),
                  y = radius * (1.f - 2.f * (u - sector)) * std::sin(half);
            auto [s, c] = dr::sincos(sector * (2.f * half) + rotation);

            // Rotation follows the image's right/up axes, as in Blender.
            // Mitsuba's local +x points left when looking along +z.
            p = Point2f(s * y - c * x, s * x + c * y);
        }
        if (ratio != 1.f)
            p.x() /= ratio;
        return p;
    }

    ScalarFloat area() const {
        if (blades == 0)
            return dr::Pi<ScalarFloat> / ratio;
        ScalarFloat n = ScalarFloat(blades);
        return 0.5f * n * std::sin(dr::TwoPi<ScalarFloat> / n) / ratio;
    }

    int blades;
    ScalarFloat rotation, ratio;
};

NAMESPACE_END(mitsuba)
