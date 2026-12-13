#pragma once

#include <mitsuba/render/medium.h>

NAMESPACE_BEGIN(mitsuba)
NAMESPACE_BEGIN(detail)

/* A fixed RGB channel has no collision support in homogeneous media
   where its extinction vanishes. In volpathmis without pathwise spectral
   MIS, use the same equal RGB mixture for each distance proposal on both
   subpaths. The simpler volpath integrator weights forward flights by
   throughput and integrates homogeneous shadow segments analytically.
   The heterogeneous plugin already uses one common tracking rate. */
template <typename Spectrum, bool SpectralMis, typename MediumPtr, typename Ray,
          typename Float, typename UInt32, typename Mask>
MI_INLINE auto sample_flight(const MediumPtr &medium, const Ray &ray, Float sample,
                             UInt32 channel, Mask homogeneous, Mask active) {
    if constexpr (is_rgb_v<Spectrum> && !SpectralMis) {
        Float u = sample * 3.f;
        UInt32 c = dr::minimum(UInt32(u), 2u);
        dr::masked(channel, homogeneous) = c;
        dr::masked(sample, homogeneous) = u - Float(c);
    }
    return medium->sample_interaction(ray, sample, channel, active);
}

template <typename Spectrum, bool SpectralMis, typename Value, typename Mask>
MI_INLINE void mix_flight_pdf(Value &pdf, Mask homogeneous) {
    // On escape these are probability masses. On collision they are
    // densities with respect to distance. Both must use the same mixture.
    if constexpr (is_rgb_v<Spectrum> && !SpectralMis)
        dr::masked(pdf, homogeneous) = Value(dr::mean(pdf));
}

template <typename MediumInteraction>
MI_INLINE auto null_probability(const MediumInteraction &mi) {
    // A zero rate in a clear channel of a homogeneous medium gives
    // sigma_n == 0 too. Such a channel supplies no null collisions.
    auto rate = mi.combined_extinction;
    return dr::mean(mi.sigma_n / dr::select(rate > 0.f, rate, 1.f));
}

template <typename MediumInteraction, typename Float>
MI_INLINE auto shadow_flight_pdf(const MediumInteraction &mi, const Float &distance) {
    // Match Medium::transmittance_eval_pdf with a finite emitter distance
    // as an additional stop. An infinite clear segment transmits one.
    auto rate = mi.combined_extinction;
    Float t = dr::minimum(distance, mi.t) - mi.mint;
    auto tr = dr::exp(dr::select(rate != 0.f, -t * rate, 0.f));
    auto pdf = dr::select(!mi.is_valid() || distance < mi.t, tr, tr * rate);
    return std::make_pair(tr, pdf);
}

NAMESPACE_END(detail)
NAMESPACE_END(mitsuba)
