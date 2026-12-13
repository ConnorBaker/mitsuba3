#pragma once

#include <mitsuba/core/vector.h>
#include <mitsuba/core/warp.h>
#include <array>
#include <cmath>
#include <limits>

NAMESPACE_BEGIN(mitsuba)

/**
 * The full raster runs right and down. In a Mitsuba camera frame +x points
 * left, +y up and +z forwards. Use Blender's angles (radians), millimetres
 * and bottom-up shift convention directly at the input boundary.
 *
 * Reference: Blender v5.3.1, intern/cycles/kernel/camera/projection.h,
 * intern/cycles/blender/camera.cpp and intern/cycles/scene/camera.cpp.
 */
template <typename Float> struct PanoramaMapping {
    using Scalar = dr::scalar_t<Float>;
    using Mask = dr::mask_t<Float>;
    using Point2f = Point<Float, 2>;
    using Vector2f = Vector<Float, 2>;
    using Vector3f = Vector<Float, 3>;

    enum class Model {
        Equirectangular, Cylindrical, CubeFace, MirrorBall,
        Equidistant, Equisolid, Polynomial
    };

    struct Projection {
        Vector3f direction;
        Float jacobian; // solid angle per unit of full normalized film area
        Mask valid;
    };

    Model model = Model::Equirectangular;
    Scalar shift_x = 0, shift_y = 0;
    Scalar lon = -dr::Pi<Scalar>, lon_span = dr::TwoPi<Scalar>,
           bottom = -dr::Pi<Scalar> / 2, height = dr::Pi<Scalar>;
    Scalar fov = dr::Pi<Scalar>, lens = 10.5f;
    Scalar width_mm = 36, height_mm = 24;
    std::array<Scalar, 5> k = {0, 0, 0, 0, 0};
    Scalar max_radius = 0;

    // Cycles defines theta as minus a polynomial in radius (mm).
    template <typename T> T angle(T r) const {
        return -((((k[4] * r + k[3]) * r + k[2]) * r + k[1]) * r + k[0]);
    }

    template <typename T> T slope(T r) const {
        return -(((T(4 * k[4]) * r + T(3 * k[3])) * r + T(2 * k[2])) * r + T(k[1]));
    }

    /// Certify monotonicity across the full shifted sensor, including any
    /// reconstruction border. Check the cubic slope at both endpoints and
    /// all its stationary points. A folded lens still supports forward rays.
    bool invertible_polynomial() const {
        if (k[0] > 0 || slope(0.) <= 0 || slope(double(max_radius)) <= 0)
            return false;
        double a = 12. * double(k[4]), b = 6. * double(k[3]), c = 2. * double(k[2]);
        auto positive = [&](double r) {
            return r <= 0 || r >= double(max_radius) || slope(r) > 0;
        };
        if (a == 0)
            return b == 0 || positive(-c / b);
        double discriminant = b * b - 4 * a * c;
        if (discriminant <= 0)
            return true;
        double q = -.5 * (b + std::copysign(std::sqrt(discriminant), b));
        return positive(q / a) && positive(c / q);
    }

    Projection project(const Point2f &uv) const {
        Float u = uv.x() + shift_x, v = 1.f - uv.y() + shift_y;
        if (model == Model::Equirectangular || model == Model::Cylindrical) {
            auto [s, c] = dr::sincos(-(lon + u * lon_span));
            Float y = bottom + v * height;
            if (model == Model::Equirectangular) {
                auto [sy, cy] = dr::sincos(y);
                return { { s * cy, sy, c * cy },
                         dr::abs(lon_span * height * cy), true };
            }
            Float inv_length = dr::rsqrt(1.f + y * y);
            return { Vector3f(s, y, c) * inv_length,
                     std::abs(lon_span * height) * inv_length * inv_length * inv_length,
                     true };
        }

        Vector2f p(0.5f - u, v - 0.5f);
        if (model == Model::CubeFace) {
            constexpr Scalar scale = dr::Pi<Scalar> / 2;
            Vector2f t = dr::tan(p * scale);
            Float inv_length = dr::rsqrt(1.f + dr::squared_norm(t));
            Float jacobian = (scale * scale) * (1.f + dr::square(t.x())) *
                             (1.f + dr::square(t.y())) *
                             inv_length * inv_length * inv_length;
            return { Vector3f(t.x(), t.y(), 1.f) * inv_length, jacobian, true };
        }

        if (model == Model::MirrorBall) {
            p *= 2.f;
            Float r2 = dr::squared_norm(p);
            Vector2f xy = p * (2.f * dr::safe_sqrt(1.f - r2));
            return { { xy.x(), xy.y(), 1.f - 2.f * r2 }, 16.f, r2 <= 1.f };
        }

        if (model != Model::Equidistant)
            p *= Vector2f(width_mm, height_mm);
        Float r2 = dr::squared_norm(p);
        if (model == Model::Equisolid) {
            Scalar limit = 2 * lens * std::sin(fov / 4);
            Float a = r2 / (4 * lens * lens);
            Vector2f xy = p * (dr::safe_sqrt(1.f - a) / lens);
            return { { xy.x(), xy.y(), 1.f - 2.f * a },
                     width_mm * height_mm / (lens * lens), r2 <= limit * limit };
        }

        bool poly = model == Model::Polynomial;
        Float r = dr::sqrt(r2), theta = poly ? angle(r) : r * fov;
        Float derivative = poly ? slope(r) : Float(fov);
        auto [s, c] = dr::sincos(theta);
        Mask center = r == 0.f;
        Float sinc = dr::select(center, derivative, s / dr::select(center, 1.f, r));
        Vector2f xy = p * sinc;
        if (poly && k[0] != 0)
            xy.y() = dr::select(center, s, xy.y());
        Float jacobian = dr::abs(sinc * derivative);
        if (poly)
            jacobian *= width_mm * height_mm;
        return { { xy.x(), xy.y(), c }, jacobian,
                 poly ? dr::abs(theta) <= fov / 2 : r2 <= 0.25f };
    }

    /// Lift a Cycles pupil sample into the plane perpendicular to the
    /// chief ray. Use the same triangle coordinates as regular_polygon_sample
    /// so a given input selects the same point as in the Cycles kernel.
    Vector3f aperture_offset(const Vector3f &direction, const Point2f &sample,
                             int blades, Scalar rotation, Scalar ratio) const {
        Point2f p;
        if (blades == 0) {
            p = warp::square_to_uniform_disk_concentric(sample);
        } else {
            Scalar half = dr::Pi<Scalar> / Scalar(blades);
            Float sector = sample.x() * Scalar(blades), index = dr::floor(sector);
            Float t = dr::sqrt(sector - index), a = 1.f - t, b = sample.y() * t;
            Float x = (a + b) * std::cos(half), y = (a - b) * std::sin(half);
            auto [s, c] = dr::sincos(index * (2 * half) + rotation);
            p = Point2f(c * x - s * y, s * x + c * y);
        }
        p.x() /= ratio;

        // Cycles projects its +x axis into the tangent plane. The mirror
        // ball uses a different camera frame with reversed handedness.
        bool mirror = model == Model::MirrorBall;
        Vector3f axis = mirror ? Vector3f(-1, 0, 0) : Vector3f(0, 0, 1);
        Vector3f u = axis - direction * dr::dot(axis, direction);
        Float length2 = dr::squared_norm(u);
        Mask stable = length2 > 1e-12f;
        u *= dr::rsqrt(dr::select(stable, length2, 1.f));
        u = dr::select(stable, u, Vector3f(0, 1, 0));
        Vector3f v = dr::cross(direction, u);
        return p.x() * u + p.y() * (mirror ? -v : v);
    }

    /// Pick the angular representative nearest the middle of the shifted film.
    static Float unwrap(Float value, Scalar center, Scalar period) {
        return value + period * dr::round((center - value) / period);
    }

    /// A shifted latitude interval can cross a pole. In that case there
    /// are two possible raster positions, distinguished by the folded flag.
    Point2f inverse_angular(const Vector3f &d, bool folded) const {
        constexpr Scalar pi = dr::Pi<Scalar>, period = dr::TwoPi<Scalar>;
        Float xz = dr::sqrt(dr::square(d.x()) + dr::square(d.z()));
        Float longitude = dr::atan2(-d.x(), dr::select(xz > 0, d.z(), 1.f));
        Float y;
        if (model == Model::Cylindrical) {
            y = d.y() / dr::select(xz > 0, xz, 1.f);
        } else {
            y = dr::atan2(d.y(), xz);
            if (folded) {
                longitude += pi;
                y = pi - y;
            }
            y = unwrap(y, bottom + height * (0.5f + shift_y), period);
        }
        longitude = unwrap(longitude, lon + lon_span * (0.5f + shift_x), period);
        return { (longitude - lon) / lon_span - shift_x,
                 1.f + shift_y - (y - bottom) / height };
    }

    Point2f inverse(const Vector3f &d, Mask &active) const {
        if (model == Model::Equirectangular || model == Model::Cylindrical) {
            // Longitude and the limiting sensor density are undefined at a pole.
            active &= dr::square(d.x()) + dr::square(d.z()) > 1e-14f;
            return inverse_angular(d, false);
        }

        Vector2f xy(d.x(), d.y()), p;
        if (model == Model::CubeFace) {
            active &= d.z() > 0;
            p = dr::atan(xy / dr::select(active, d.z(), 1.f)) * (2 * dr::InvPi<Scalar>);
            p.x() = unwrap(p.x(), -shift_x, 2);
            p.y() = unwrap(p.y(),  shift_y, 2);
        } else if (model == Model::MirrorBall) {
            active &= d.z() > -1.f;
            p = xy * dr::rsqrt(dr::select(active, 8.f * (1.f + d.z()), 1.f));
        } else {
            Float rho = dr::norm(xy), theta = dr::atan2(rho, d.z());
            active &= (rho > 0 || d.z() > 0) && theta <= fov / 2;
            Float radius;
            if (model == Model::Equidistant) {
                radius = theta / fov;
            } else if (model == Model::Equisolid) {
                radius = 2 * lens * dr::sin(0.5f * theta);
            } else {
                // A bracketed solve cannot escape the calibrated interval.
                // One Newton step also recovers the derivative of the root.
                // atan2(sin(theta), cos(theta)) can fall a few ulps below
                // a nonzero angle at the optical center.
                constexpr Scalar eps = 4 * std::numeric_limits<Scalar>::epsilon();
                Scalar min_angle = -k[0], max_angle = angle(max_radius);
                active &= theta >= min_angle - eps && theta <= max_angle + eps;
                theta = dr::clip(theta, min_angle, max_angle);
                Float lo = 0, hi = max_radius;
                for (int i = 0; i < 20; ++i) {
                    Float mid = 0.5f * (lo + hi);
                    Mask lower = angle(mid) < theta;
                    lo = dr::select(lower, mid, lo);
                    hi = dr::select(lower, hi, mid);
                }
                radius = 0.5f * (lo + hi);
                radius += (theta - angle(radius)) / slope(radius);
                radius = dr::clip(radius, 0.f, max_radius);
            }
            p = xy * (radius / dr::select(rho > 0, rho, 1.f));
            if (model != Model::Equidistant)
                p /= Vector2f(width_mm, height_mm);
        }
        return { 0.5f - p.x() - shift_x, 0.5f - p.y() + shift_y };
    }
};

NAMESPACE_END(mitsuba)
