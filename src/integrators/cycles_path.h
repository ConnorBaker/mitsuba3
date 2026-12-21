#pragma once

#include <mitsuba/core/properties.h>
#include <mitsuba/render/bsdf.h>

NAMESPACE_BEGIN(mitsuba)

/** Cycles path controls shared by the surface and volumetric tracers.
 *  The defaults leave the budgets unlimited. A null collision from delta
 *  tracking is neither a surface crossing nor a scattering vertex.
 */
template <typename Float> struct CyclesPathControls {
    using Mask = dr::mask_t<Float>;
    using UInt32 = dr::uint32_array_t<Float>;
    using ScalarFloat = dr::scalar_t<Float>;

    int transparent, diffuse, glossy, transmission, volume;
    ScalarFloat filter_glossy;
    bool film_transparent;

    explicit CyclesPathControls(const Properties &props, bool volumetric) {
        transparent = props.get<int>("transparent_max_depth", -1);
        if (transparent < -1)
            Throw("transparent_max_depth must be non-negative or -1.");

        ScalarFloat blur = props.get<ScalarFloat>("blur_glossy", 0.f);
        if (blur < 0.f)
            Throw("blur_glossy must be non-negative.");
        filter_glossy = blur == 0.f ? 0.f : 1.f / blur;
        film_transparent = props.get<bool>("film_transparent", false);

        bool limits = props.get<bool>("cycles_lobe_limits", false);
        auto read_limit = [&](const char *key) {
            if (!limits && props.has_property(key))
                Throw("Unsupported per-lobe limit '%s'. Set the per-lobe "
                      "limits to max_bounces in the source scene or explicitly "
                      "enable cycles_lobe_limits to truncate transport.", key);
            int value = props.get<int>(key, -1);
            if (value < -1)
                Throw("%s must be non-negative or -1.", key);
            return value;
        };
        diffuse = read_limit("diffuse_max_depth");
        glossy = read_limit("glossy_max_depth");
        transmission = read_limit("transmission_max_depth");
        volume = volumetric ? read_limit("volume_max_depth") : -1;
    }

    // Cycles 5.3 uses a finite 1e6 factor on singular microfacet events.
    // Keep this approximation local to Filter Glossy. A Mitsuba delta
    // sample carries probability mass for transport, not a solid-angle PDF.
    // Null crossings are excluded by the caller and never affect history.
    Float history_pdf(const Float &pdf, const Mask &singular) const {
        if (filter_glossy == 0.f)
            return pdf;
        return dr::select(singular, 1.e6f * pdf, pdf);
    }

    struct State {
        UInt32 panes = 0u, diffuse = 0u, glossy = 0u, transmission = 0u, volume = 0u;
        Mask stop_next = false, stop_scattering = false;

        DRJIT_STRUCT(State, panes, diffuse, glossy, transmission, volume,
                     stop_next, stop_scattering)
    };

    // Cycles 5.3 passes UI count + 1 to path_state_next() for real
    // events. Keep terminal emission and subsequent null crossings.
    void charge(State &s, UInt32 &count, int limit, Mask event) const {
        if (limit >= 0) {
            count += dr::select(event, 1u, 0u);
            s.stop_scattering |= count > (uint32_t) limit;
        }
    }

    void surface(State &s, const UInt32 &type, Mask real, Mask crossing) const {
        if (transparent >= 0) {
            s.panes += dr::select(crossing, 1u, 0u);
            s.stop_next |= crossing && s.panes >= (uint32_t) transparent;
        }
        if (diffuse >= 0 || glossy >= 0 || transmission >= 0) {
            Mask transmit = has_flag(type, BSDFFlags::Transmission),
                 matte = has_flag(type, BSDFFlags::Diffuse);
            // Translucent transmission spends only the transmission budget.
            charge(s, s.transmission, transmission, real && transmit);
            charge(s, s.diffuse, diffuse, real && !transmit && matte);
            charge(s, s.glossy, glossy, real && !transmit && !matte);
        }
    }
};

NAMESPACE_END(mitsuba)
