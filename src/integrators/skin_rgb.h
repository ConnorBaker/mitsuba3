// SPDX-License-Identifier: Apache-2.0
// RGB g=0 transport formulas matched to Blender 5.3.1 Cycles Random Walk Skin.
#pragma once

#include <drjit/array.h>
#include <drjit/math.h>

namespace skin_rgb {
namespace dr = drjit;

template <typename F> using RGB = dr::Array<F, 3>;
template <typename F> using Vec2 = dr::Array<F, 2>;
template <typename F> using Vec3 = dr::Array<F, 3>;

inline constexpr float inv_pi = 0.31830988618379067f;

// Radii and distances use world scene units. Lobe selection is accounted for
// once here. The BSSRDF proposal does not multiply a transmission BSDF at entry.
template <typename F> struct Coefficients {
    RGB<F> radius, extinction, scattering, albedo, throughput;
    F eta;
    dr::mask_t<F> active;
};

template <typename F>
Coefficients<F> coefficients(const RGB<F> &color, const RGB<F> &radius_ratio,
                             F scale, F ior, const RGB<F> &before,
                             const RGB<F> &surface_weight, F subsurface_weight,
                             F pick_probability) {
    const RGB<F> base = dr::clip(color, 0.f, 1.f);
    const RGB<F> authored = dr::maximum(radius_ratio * scale, 0.f);
    const F eta = dr::clip(ior, 1.01f, 3.8f);
    const F skin_weight = dr::clip(subsurface_weight, 0.f, 1.f);
    const RGB<F> closure_weight = base * skin_weight * surface_weight;
    const auto active = dr::all(authored >= 1e-8f) && skin_weight > 1e-5f &&
                        dr::abs(dr::sum(closure_weight) / 3.f) >= 1e-5f &&
                        pick_probability > 0.f && pick_probability <= 1.f;
    const F inv_eta = dr::rcp(eta);
    const F fresnel = inv_eta * (-1.440f * inv_eta + .710f) + .668f + .0636f * eta;
    const F extrapolation = (4.f / 3.f) * (1.f + fresnel) / (1.f - fresnel);
    RGB<F> lower(0.f), upper(1.f), mid;
    for (int i = 0; i < 12; ++i) {
        mid = .5f * (lower + upper);
        const RGB<F> distance = dr::sqrt(3.f * (1.f - mid));
        const RGB<F> reflectance =
            .5f * mid * (1.f + dr::exp(-extrapolation * distance)) * dr::exp(-distance);
        const auto move_lower = reflectance < base;
        lower = dr::select(move_lower, mid, lower);
        upper = dr::select(move_lower, upper, mid);
    }
    mid = dr::select(base >= .995f, RGB<F>(.999999f), mid);
    mid = dr::select(base < 1e-4f, RGB<F>(0.f), mid);
    const RGB<F> radius = authored * dr::sqrt(3.f * (1.f - mid));
    const RGB<F> sigma_t = dr::rcp(dr::maximum(radius, 1e-16f));

    // Chiang coefficient mapping for g=0, after the Skin dipole radius fit.
    const RGB<F> blend = dr::pow(base, .25f);
    const RGB<F> unbounded =
        (1.f - blend) * 1.8260523782f *
            dr::pow(dr::atan((4.98511194385f + .127355959438f) * base), 1.09686102424f) +
        blend * .496310210422f *
            dr::pow(dr::atan((4.23190299701f + .00310603949088f) * base), 2.40602999408f);
    const RGB<F> alpha = dr::clip(unbounded, 0.f, .999999f);
    const RGB<F> compensated = dr::maximum(alpha, .2f);
    const F safe_pick = dr::select(active, pick_probability, F(1.f));
    const auto has_base = base != 0.f;
    const RGB<F> picked = before * (closure_weight / safe_pick);
    const RGB<F> ratio = dr::select(has_base, picked / dr::select(has_base, base, RGB<F>(1.f)),
                                    RGB<F>(0.f));
    const RGB<F> throughput = ratio * dr::minimum(alpha / .2f, 1.f);
    return { radius, sigma_t, sigma_t * compensated, compensated,
             dr::select(active, throughput, RGB<F>(0.f)), eta, active };
}

template <typename F> struct ChannelSample {
    RGB<F> probability;
    dr::uint32_array_t<F> channel;
    F remapped;
};

template <typename F>
ChannelSample<F> sample_channel(const RGB<F> &albedo, const RGB<F> &throughput, F sample) {
    using U = dr::uint32_array_t<F>;
    const RGB<F> weights = dr::abs(albedo * throughput);
    const F sum = dr::sum(weights);
    const auto valid = (1.f - sum) < 1.f;
    const RGB<F> p = dr::select(valid, weights / dr::select(valid, sum, F(1.f)),
                               RGB<F>(1.f / 3.f));
    const F end_g = p[0] + p[1];
    const auto red = sample < p[0];
    const auto green = sample < end_g;
    const U channel = dr::select(red, U(0), dr::select(green, U(1), U(2)));
    const F start = dr::select(red, F(0.f), dr::select(green, p[0], end_g));
    const auto in_range = sample < end_g + p[2];
    const F probability = dr::select(red, p[0], dr::select(green, p[1], p[2]));
    const F local = (sample - start) / dr::select(in_range, probability, F(1.f));
    return { p, channel, dr::select(in_range, local, sample) };
}

template <typename F> struct Flight {
    F distance;
    RGB<F> transmittance, channel_density, throughput;
    dr::mask_t<F> escaped;
};

// The first step in Cycles is unguided. The owner query supplies its nearest
// boundary distance, or infinity for a miss.
template <typename F>
Flight<F> first_flight(const Coefficients<F> &c, const ChannelSample<F> &channel,
                       F random_distance, F boundary_distance) {
    const F ext = dr::select(channel.channel == 0u, c.extinction[0],
                             dr::select(channel.channel == 1u, c.extinction[1], c.extinction[2]));
    const F sampled = -dr::log(1.f - random_distance) / ext;
    const auto escaped = boundary_distance < sampled;
    const F distance = dr::select(escaped, boundary_distance, sampled);
    const RGB<F> transmittance = dr::exp(-c.extinction * distance);
    const RGB<F> pdf = dr::select(escaped, transmittance, c.extinction * transmittance);
    const RGB<F> factor = dr::select(escaped, transmittance, c.scattering * transmittance);
    const F mixture = dr::dot(channel.probability, pdf);
    const auto valid = mixture > 0.f && c.active;
    const RGB<F> throughput = c.throughput * factor / dr::select(valid, mixture, F(1.f));
    return { distance, transmittance, pdf,
             dr::select(valid, throughput, RGB<F>(0.f)), escaped };
}

template <typename F> struct Basis {
    Vec3<F> x, y;
};

template <typename F>
Basis<F> basis(const Vec3<F> &normal) {
    const Vec3<F> cross_source(normal[2] - normal[1], normal[0] - normal[2],
                              normal[1] - normal[0]);
    const Vec3<F> diagonal(0.f, normal[0] + normal[2], -normal[1] - normal[0]);
    const auto non_diagonal = (normal[0] != normal[1]) || (normal[0] != normal[2]);
    const Vec3<F> x = dr::normalize(dr::select(non_diagonal, cross_source, diagonal));
    return { x, dr::cross(normal, x) };
}

template <typename F>
Vec2<F> concentric_disk(const Vec2<F> &sample) {
    const Vec2<F> uv = 2.f * sample - 1.f;
    const auto use_x = dr::abs(uv[0]) > dr::abs(uv[1]);
    const F radius = dr::select(use_x, uv[0], uv[1]);
    const F numerator = dr::select(use_x, uv[1], uv[0]);
    const F ratio = numerator / dr::select(radius != 0.f, radius, F(1.f));
    const F phi = dr::select(use_x, .7853981633974483f * ratio,
                             1.5707963267948966f - .7853981633974483f * ratio);
    const auto [sine, cosine] = dr::sincos(phi);
    return Vec2<F>(radius * cosine, radius * sine);
}

template <typename F>
Vec3<F> cosine_direction(const Vec3<F> &normal, const Vec2<F> &sample) {
    const auto frame = basis(normal);
    const Vec2<F> disk = concentric_disk(sample);
    return frame.x * disk[0] + frame.y * disk[1] +
           normal * dr::sqrt(dr::maximum(1.f - dr::squared_norm(disk), 0.f));
}

template <typename F> struct Direction {
    Vec3<F> value;
    dr::mask_t<F> active;
};

template <typename F>
Direction<F> sample_entry(const Vec3<F> &wi, const Vec3<F> &normal,
                          const Vec3<F> &geometric, F eta, const Vec2<F> &sample) {
    const auto frame = basis(normal);
    const auto cosine_arm = sample[0] < .5f;
    const Vec2<F> uniform(dr::select(cosine_arm, 2.f * sample[0],
                                    2.f * (sample[0] - .5f)), sample[1]);

    // GGX visible-normal sampling with fixed alpha=1.
    const Vec3<F> w = dr::normalize(Vec3<F>(dr::dot(frame.x, wi), dr::dot(frame.y, wi),
                                           dr::dot(normal, wi)));
    const F lensq = dr::square(w[0]) + dr::square(w[1]);
    const auto oblique = lensq > 1e-7f;
    const Vec3<F> x = dr::select(oblique, Vec3<F>(-w[1], w[0], 0.f) *
                                        dr::rsqrt(dr::select(oblique, lensq, F(1.f))),
                                Vec3<F>(1.f, 0.f, 0.f));
    const Vec3<F> y = dr::select(oblique, dr::cross(w, x), Vec3<F>(0.f, 1.f, 0.f));
    Vec2<F> t = concentric_disk(uniform);
    const F interpolation = .5f * (1.f + w[2]);
    const F cap = dr::sqrt(dr::maximum(1.f - dr::square(t[0]), 0.f));
    t[1] = cap + interpolation * (t[1] - cap);
    const Vec3<F> local_h = x * t[0] + y * t[1] +
                           w * dr::sqrt(dr::maximum(1.f - dr::squared_norm(t), 0.f));
    const Vec3<F> h = dr::normalize(Vec3<F>(local_h[0], local_h[1], dr::maximum(0.f, local_h[2])));
    const Vec3<F> wh = frame.x * h[0] + frame.y * h[1] + normal * h[2];
    const F neta = dr::rcp(eta);
    const F cosine = dr::dot(wh, wi);
    const F dnp = dr::maximum(dr::sqrt(dr::maximum(1.f - dr::square(neta) *
                                                       (1.f - dr::square(cosine)), 0.f)), 1e-7f);
    const Vec3<F> refracted = -neta * wi + (neta * cosine - dnp) * wh;
    const Vec3<F> direction = dr::select(cosine_arm, cosine_direction(-normal, uniform), refracted);
    return { direction, (cosine_arm || dr::dot(normal, wi) > 0.f) &&
                        dr::dot(geometric, direction) < 0.f };
}

template <typename F> struct Exit {
    RGB<F> value_cosine;
    F pdf;
};

template <typename F>
Exit<F> evaluate_exit(const Vec3<F> &normal, const Vec3<F> &outgoing) {
    const F pdf = dr::maximum(0.f, dr::dot(normal, outgoing)) * inv_pi;
    return { RGB<F>(pdf), pdf };
}

template <typename F>
F exit_shadowing(const Vec3<F> &smooth, const Vec3<F> &closure,
                 const Vec3<F> &direction, bool use_correction) {
    const F projected = dr::dot(smooth, direction);
    const F deviation = dr::dot(smooth, closure);
    const auto unchanged = dr::all(smooth == closure);
    const auto keep = projected * deviation * dr::dot(closure, direction) >= 0.f;
    if (!use_correction)
        return dr::select(unchanged || keep, F(1.f), F(0.f));

    const F cos_i = dr::abs(projected);
    const F cos_d = dr::abs(deviation);
    const F tan2_d = dr::rcp(dr::maximum(dr::square(cos_d), 1.e-12f)) - 1.f;
    const F tan2_i = dr::maximum(dr::rcp(dr::maximum(dr::square(cos_i), 1.e-12f)) - 1.f, 0.f);
    const F alpha2 = dr::clip(.125f * tan2_d, 0.f, 1.f);
    const F lambda = .5f * (dr::sqrt(1.f + alpha2 * tan2_i) - 1.f);
    const F factor = dr::select(cos_i < 1.e-6f, F(0.f), dr::rcp(1.f + lambda));
    const F weight = dr::select((cos_d >= 1.f) || (cos_i >= 1.f), F(1.f), factor);
    return dr::select(unchanged, F(1.f), dr::select(keep, weight, F(0.f)));
}

template <typename F>
Direction<F> sample_exit(const Vec3<F> &normal, const Vec3<F> &geometric,
                         const Vec2<F> &sample) {
    const Vec3<F> d = cosine_direction(normal, sample);
    return { d, dr::dot(geometric, d) > 0.f };
}

} // namespace skin_rgb
