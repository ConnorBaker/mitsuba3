#include <mitsuba/core/ray.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/render/records.h>
#include "cycles_path.h"
#include <mitsuba/render/medium.h>
#include <mitsuba/render/phase.h>
#include "volume_sampling.h"


NAMESPACE_BEGIN(mitsuba)

/**!

.. _integrator-volpath:

Volumetric path tracer (:monosp:`volpath`)
-------------------------------------------

.. pluginparameters::

 * - max_depth
   - |int|
   - Specifies the longest path depth in the generated output image (where -1 corresponds to
     :math:`\infty`). A value of 1 will only render directly visible light sources. 2 will lead
     to single-bounce (direct-only) illumination, and so on. (Default: -1)

 * - cycles_lobe_limits
   - |bool|
   - Enable Cycles bounce limits as on :monosp:`path`. In addition,
     :paramtype:`volume_max_depth` limits real volume scatters. Zero
     allows direct scattering, -1 leaves the count unlimited. Neither
     transparent boundaries nor tracking collisions spend this budget.

 * - film_transparent, transparent_max_depth, blur_glossy
   - |bool|, |int|, |float|
   - Same background, null surface and roughness controls as :monosp:`path`.

 * - rr_depth
   - |int|
   - Specifies the minimum path depth, after which the implementation will start to use the
     *russian roulette* path termination criterion. (Default: 5)

 * - clamp_direct, clamp_indirect
   - |float|
   - Upper limits on the mean channel value of a single direct or indirect light contribution,
     with the same semantics as in the :ref:`path <integrator-path>` plugin. Zero disables the
     clamp. (Default: 0)

This plugin provides a volumetric path tracer that can be used to compute approximate solutions
of the radiative transfer equation. Its implementation makes use of multiple importance sampling
to combine BSDF and phase function sampling with direct illumination sampling strategies. On
surfaces, it behaves exactly like the standard path tracer.

This integrator has special support for index-matched transmission events (i.e. surface scattering
events that do not change the direction of light). As a consequence, participating media enclosed by
a stencil shape are rendered considerably more efficiently when this shape
has a :ref:`null <bsdf-null>` or :ref:`thin dielectric <bsdf-thindielectric>` BSDF assigned
to it (as compared to, say, a :ref:`dielectric <bsdf-dielectric>` or
:ref:`roughdielectric <bsdf-roughdielectric>` BSDF).

.. note:: RGB homogeneous free flights sample a mixture weighted by the
    incoming throughput. For media with spectrally varying extinction
    the :ref:`volumetric path tracer with spectral MIS <integrator-volpathmis>`
    also accounts for the full path when weighting competing proposals.

.. warning:: This integrator does not support forward-mode differentiation.

.. tabs::
    .. code-tab::  xml

        <integrator type="volpath">
            <integer name="max_depth" value="8"/>
        </integrator>

    .. code-tab:: python

        'type': 'volpath',
        'max_depth': 8

*/
template <typename Float, typename Spectrum>
class VolumetricPathIntegrator : public MonteCarloIntegrator<Float, Spectrum> {

public:
    MI_IMPORT_BASE(MonteCarloIntegrator, m_max_depth, m_rr_depth,
                   m_clamp_direct, m_clamp_indirect, clamp_contribution)
    MI_IMPORT_TYPES(Scene, Sampler, Emitter, EmitterPtr, BSDF, BSDFPtr,
                     Medium, MediumPtr, PhaseFunctionContext)

    VolumetricPathIntegrator(const Properties &props)
        : Base(props), m_controls(props, true) { }

    bool supports_nee_bounce_limits() const override { return true; }

    MI_INLINE
    Float index_spectrum(const UnpolarizedSpectrum &spec, const UInt32 &idx) const {
        Float m = spec[0];
        if constexpr (is_rgb_v<Spectrum>) { // Handle RGB rendering
            dr::masked(m, idx == 1u) = spec[1];
            dr::masked(m, idx == 2u) = spec[2];
        } else {
            DRJIT_MARK_USED(idx);
        }
        return m;
    }

    // Adapt the RGB distance mixture to the absolute throughput, as in
    // Chiang, Kutz and Burley (2016). Albedo can vary over the flight,
    // so use only the incident throughput. Even a transparent channel
    // contributes to the escape mass. Reserve a small uniform component
    // to keep every interval representable when splitting the variate.
    MI_INLINE UnpolarizedSpectrum choose_flight_channel(
        const Spectrum &throughput, Float &sample, UInt32 &channel,
        Mask homogeneous) const {
        if constexpr (is_rgb_v<Spectrum>) {
            constexpr float floor = 1.f / 256.f;
            UnpolarizedSpectrum beta = dr::abs(dr::detach(unpolarized_spectrum(throughput)));
            Float sum = dr::sum(beta);
            Mask valid = dr::isfinite(sum) && sum > 1e-30f;
            auto q = dr::select(valid, beta / dr::select(valid, sum, 1.f), 1.f / 3.f);
            q = floor + (1.f - 3.f * floor) * q;

            Float a = q[0], b = 1.f - q[2];
            Mask red = sample < a, blue = sample >= b;
            Float lo = dr::select(red, 0.f, dr::select(blue, b, a)),
                  hi = dr::select(blue, 1.f, dr::select(red, a, b));
            dr::masked(channel, homogeneous) =
                dr::select(red, 0u, dr::select(blue, 2u, 1u));
            dr::masked(sample, homogeneous) =
                dr::minimum((sample - lo) / (hi - lo), dr::OneMinusEpsilon<Float>);
            // Evaluate the actual interval widths, including rounding of b.
            return UnpolarizedSpectrum(a, b - a, 1.f - b);
        } else {
            return 1.f;
        }
    }

    std::pair<Spectrum, Mask> sample(const Scene *scene,
                                     Sampler *sampler,
                                     const Ray3f &ray_,
                                     const Medium *initial_medium,
                                     Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::SamplingIntegratorSample, active);

        Mask valid_ray = false;

        Ray3f ray = ray_;

        // Tracks radiance scaling due to index of refraction changes
        Float eta(1.f);

        Spectrum throughput(1.f), result(0.f);
        MediumPtr medium = initial_medium;
        MediumInteraction3f mei = dr::zeros<MediumInteraction3f>();
        Mask specular_chain = active;
        UInt32 depth = 0;
        UInt32 ray_mask = +RayMask::Primary | +RayMask::Camera;

        // Null tests fold to literals in scenes without null shapes
        bool has_null = scene->has_null_shapes();

        UInt32 channel = 0;
        if (is_rgb_v<Spectrum>) {
            uint32_t n_channels = (uint32_t) dr::size_v<Spectrum>;
            channel = (UInt32) dr::minimum(sampler->next_1d(active) * n_channels, n_channels - 1);
        }

        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        Mask needs_intersection = true;
        Interaction3f last_scatter_event = dr::zeros<Interaction3f>();
        Float last_scatter_direction_pdf = 1.f;

        // Set up a Dr.Jit loop (optimizes away to a normal loop in scalar mode,
        // generates wavefront or megakernel renderer based on configuration).
        // Register everything that changes as part of the loop here
        struct LoopState {
            Mask active;
            UInt32 depth;
            Ray3f ray;
            Spectrum throughput;
            Spectrum result;
            SurfaceInteraction3f si;
            MediumInteraction3f mei;
            MediumPtr medium;
            Float eta;
            Interaction3f last_scatter_event;
            Float last_scatter_direction_pdf;
            Mask needs_intersection;
            Mask specular_chain;
            Mask valid_ray;
            UInt32 ray_mask;
            Sampler* sampler;
            typename CyclesPathControls<Float>::State budgets = { };
            Float min_ray_pdf = dr::Infinity<Float>;

            DRJIT_STRUCT(LoopState, active, depth, ray, throughput, result, \
                si, mei, medium, eta, last_scatter_event, \
                last_scatter_direction_pdf, needs_intersection, \
                specular_chain, valid_ray, ray_mask, sampler, budgets, min_ray_pdf)
        } ls = {
            active,
            depth,
            ray,
            throughput,
            result,
            si,
            mei,
            medium,
            eta,
            last_scatter_event,
            last_scatter_direction_pdf,
            needs_intersection,
            specular_chain,
            valid_ray,
            ray_mask,
            sampler
        };

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [](const LoopState& ls) { return ls.active; },
            [this, scene, channel, has_null](LoopState& ls) {

            Mask& active = ls.active;
            UInt32& depth = ls.depth;
            Ray3f& ray = ls.ray;
            Spectrum& throughput = ls.throughput;
            Spectrum& result = ls.result;
            SurfaceInteraction3f& si = ls.si;
            MediumInteraction3f& mei = ls.mei;
            MediumPtr& medium = ls.medium;
            Float& eta = ls.eta;
            Interaction3f& last_scatter_event = ls.last_scatter_event;
            Float& last_scatter_direction_pdf = ls.last_scatter_direction_pdf;
            Mask& needs_intersection = ls.needs_intersection;
            Mask& specular_chain = ls.specular_chain;
            Mask& valid_ray = ls.valid_ray;
            UInt32& ray_mask = ls.ray_mask;
            Sampler* sampler = ls.sampler;

            // ----------------- Handle termination of paths ------------------
            // Russian roulette: try to keep path weights equal to one, while accounting for the
            // solid angle compression at refractive index boundaries. Stop with at least some
            // probability to avoid getting stuck (e.g. due to total internal reflection)
            active &= dr::any(unpolarized_spectrum(throughput) != 0.f);
            Float q = dr::minimum(dr::max(unpolarized_spectrum(throughput)) * dr::square(eta), .95f);
            Mask perform_rr = (depth > (uint32_t) m_rr_depth);
            active &= sampler->next_1d(active) < q || !perform_rr;
            dr::masked(throughput, perform_rr) *= dr::rcp(dr::detach(q));

            active &= depth < (uint32_t) m_max_depth;
            if (dr::none_or<false>(active))
                return;

            // ----------------------- Sampling the RTE -----------------------
            Mask active_medium  = active && (medium != nullptr);
            Mask active_surface = active && !active_medium;
            Mask act_null_scatter = false, act_medium_scatter = false,
                 escaped_medium = false;

            Float real_scatter_prob = 1.f;
            // If the medium does not have a spectrally varying extinction,
            // we can perform a few optimizations to speed up rendering
            Mask is_spectral = active_medium;
            Mask not_spectral = false;
            if (dr::any_or<true>(active_medium)) {
                is_spectral &= medium->has_spectral_extinction();
                not_spectral = !is_spectral && active_medium;
            }

            if (dr::any_or<true>(active_medium)) {
                Mask homogeneous = active_medium && medium->is_homogeneous();
                UInt32 flight_channel = channel;
                Float distance_sample = sampler->next_1d(active_medium);
                auto proposal = choose_flight_channel(throughput, distance_sample,
                                                       flight_channel, homogeneous);
                mei = medium->sample_interaction(ray, distance_sample,
                                                 flight_channel, active_medium);
                Mask source = active_medium && medium->has_emission();
                if (this->hide_emitters())
                    source &= depth > 0u;
                // The analytic emission integral needs the full surface segment.
                dr::masked(ray.maxt, homogeneous && !source && mei.is_valid()) = mei.t;
                Mask intersect = needs_intersection && active_medium;
                if (dr::any_or<true>(intersect))
                    dr::masked(si, intersect) = scene->ray_intersect(
                        ray, +RayFlags::Default, false, ray_mask, intersect);
                needs_intersection &= !active_medium;

                dr::masked(mei.t, active_medium && (si.t < mei.t)) = dr::Infinity<Float>;
                source &= homogeneous || mei.is_valid();
                if (dr::any_or<true>(source)) {
                    auto emitted = medium->segment_emission(
                        mei, dr::minimum(si.t, ray.maxt), source);
                    dr::masked(result, source) += clamp_contribution(
                        throughput * emitted, depth == 0u);
                    // On transparent film, visibility comes from attenuation.
                    // A source in clear air adds light without adding opacity.
                    if (!m_controls.film_transparent)
                        valid_ray |= source && dr::any(emitted != 0.f);
                }
                if (dr::any_or<true>(is_spectral)) {
                    auto [tr, free_flight_pdf] = medium->transmittance_eval_pdf(mei, si, is_spectral);
                    Float tr_pdf = index_spectrum(free_flight_pdf, channel);
                    if constexpr (is_rgb_v<Spectrum>)
                        dr::masked(tr_pdf, homogeneous) = dr::dot(proposal, free_flight_pdf);
                    dr::masked(throughput, is_spectral) *= dr::select(tr_pdf > 0.f, tr / tr_pdf, 0.f);
                }

                escaped_medium = active_medium && !mei.is_valid();
                active_medium &= mei.is_valid();

                // Handle null and real scatter events
                Float null_scatter_prob = detail::null_probability(mei);
                real_scatter_prob = 1.f - null_scatter_prob;
                Mask null_scatter = sampler->next_1d(active_medium) < null_scatter_prob;

                act_null_scatter |= null_scatter && active_medium;
                act_medium_scatter |= !act_null_scatter && active_medium;

                if (dr::any_or<true>(is_spectral && act_null_scatter))
                    dr::masked(throughput, is_spectral && act_null_scatter) *=
                        mei.sigma_n / null_scatter_prob;

                // Keep free-flight attenuation through the terminal segment.
                // A real scattering event on it would exceed the budget.
                active &= !(act_medium_scatter && ls.budgets.stop_scattering);
                act_medium_scatter &= active;
                m_controls.charge(ls.budgets, ls.budgets.volume, m_controls.volume,
                                  act_medium_scatter);
                dr::masked(depth, act_medium_scatter) += 1;
                dr::masked(last_scatter_event, act_medium_scatter) = mei;
            }

            // Dont estimate lighting if we exceeded number of bounces
            active &= depth < (uint32_t) m_max_depth;
            act_medium_scatter &= active;

            if (dr::any_or<true>(act_null_scatter)) {
                dr::masked(ray.o, act_null_scatter) = mei.p;
                dr::masked(si.t, act_null_scatter) = si.t - mei.t;
            }

            if (dr::any_or<true>(act_medium_scatter)) {
                if (dr::any_or<true>(is_spectral))
                    dr::masked(throughput, is_spectral && act_medium_scatter) *=
                        mei.sigma_s / real_scatter_prob;
                if (dr::any_or<true>(not_spectral))
                    dr::masked(throughput, not_spectral && act_medium_scatter) *= mei.sigma_s / mei.sigma_t;

                PhaseFunctionContext phase_ctx(sampler);
                auto phase = mei.medium->phase_function();

                // --------------------- Emitter sampling ---------------------
                Mask sample_emitters = mei.medium->use_emitter_sampling();
                valid_ray |= act_medium_scatter;
                specular_chain &= !act_medium_scatter;
                specular_chain |= act_medium_scatter && !sample_emitters;

                Mask active_e = act_medium_scatter && sample_emitters;
                if (dr::any_or<true>(active_e)) {
                    // Cycles counts completed real scatters before this event.
                    auto [emitted, ds] = sample_emitter(
                        mei, scene, sampler, medium, channel, depth - 1u, active_e);
                    active_e &= ds.pdf != 0.f;
                    auto [phase_val, phase_pdf] = phase->eval_pdf(phase_ctx, mei, ds.d, active_e);
                    // 'depth' already counts this scattering event
                    dr::masked(result, active_e) += clamp_contribution(
                        throughput * phase_val * emitted *
                            mis_weight(ds.pdf, dr::select(ds.delta, 0.f, phase_pdf)),
                        depth == 1u);
                }

                // ------------------ Phase function sampling -----------------
                dr::masked(phase, !act_medium_scatter) = nullptr;
                auto [wo, phase_weight, phase_pdf] = phase->sample(phase_ctx, mei,
                    sampler->next_1d(act_medium_scatter),
                    sampler->next_2d(act_medium_scatter),
                    act_medium_scatter);
                active &= !act_medium_scatter || (phase_pdf > 0.f);
                act_medium_scatter &= active;
                if (m_controls.filter_glossy != 0.f)
                    dr::masked(ls.min_ray_pdf, act_medium_scatter) =
                        dr::minimum(ls.min_ray_pdf, phase_pdf);
                Ray3f new_ray  = mei.spawn_ray(wo);
                dr::masked(ray, act_medium_scatter) = new_ray;
                needs_intersection |= act_medium_scatter;
                dr::masked(last_scatter_direction_pdf, act_medium_scatter) = phase_pdf;
                dr::masked(throughput, act_medium_scatter) *= phase_weight;
                dr::masked(ray_mask, act_medium_scatter) =
                    +RayMask::Secondary | +RayMask::VolumeScatter;
            }

            // --------------------- Surface Interactions ---------------------
            active_surface |= escaped_medium;
            Mask intersect = active_surface && needs_intersection;
            if (dr::any_or<true>(intersect))
                dr::masked(si, intersect) = scene->ray_intersect(
                    ray, +RayFlags::Default, false, ray_mask, intersect);

            if (dr::any_or<true>(active_surface)) {
                // ---------------- Intersection with emitters ----------------
                Mask ray_from_camera = active_surface && (depth == 0u);
                Mask count_direct = ray_from_camera || specular_chain;
                // Reusing the trace's ray mask hides an invisible environment
                // from escaped depth-0 rays
                EmitterPtr emitter = si.emitter(scene, ray_mask);
                Mask active_e = active_surface && (emitter != nullptr);
                if (m_controls.film_transparent)
                    active_e &= !(ray_from_camera && !si.is_valid());

                // Rays that see an emitter through the mask are valid samples.
                // This includes escaped rays reaching a visible environment.
                valid_ray |= active_e;
                if (dr::any_or<true>(active_e)) {
                    Float emitter_pdf = 1.0f;
                    if (dr::any_or<true>(active_e && !count_direct)) {
                        // Get the PDF of sampling this emitter using next event estimation
                        DirectionSample3f ds(scene, si, last_scatter_event, ray_mask);
                        emitter_pdf = scene->pdf_emitter_direction(last_scatter_event, ds, active_e);
                    }
                    Spectrum emitted = emitter->eval(si, active_e);
                    Spectrum contrib = dr::select(count_direct, throughput * emitted,
                                                  throughput * mis_weight(last_scatter_direction_pdf, emitter_pdf) * emitted);
                    dr::masked(result, active_e) += clamp_contribution(contrib, depth <= 1u);
                }
            }
            active_surface &= si.is_valid() && !ls.budgets.stop_next;
            if (dr::any_or<true>(active_surface)) {
                // --------------------- Emitter sampling ---------------------
                BSDFContext ctx;
                BSDFPtr bsdf  = si.bsdf();
                if (m_controls.filter_glossy != 0.f)
                    si.min_alpha = .5f * dr::safe_sqrt(1.f - m_controls.filter_glossy * ls.min_ray_pdf);
                Mask can_cross = has_null ? bsdf->has_flag(BSDFFlags::Null) : Mask(false),
                     depth_ok = (depth + 1 < (uint32_t) m_max_depth) && !ls.budgets.stop_scattering;
                if (m_controls.film_transparent)
                    valid_ray |= active_surface && !can_cross;
                Mask active_e = active_surface && depth_ok && bsdf->has_flag(BSDFFlags::Smooth);

                if (likely(dr::any_or<true>(active_e))) {
                    auto [emitted, ds] = sample_emitter(
                        si, scene, sampler, medium, channel, depth, active_e);
                    active_e &= ds.pdf != 0.f;

                    // Query the BSDF for that emitter-sampled direction
                    Vector3f wo       = si.to_local(ds.d);
                    Spectrum bsdf_val = bsdf->eval(ctx, si, wo, active_e);
                    bsdf_val = si.to_world_mueller(bsdf_val, -wo, si.wi);

                    // Determine probability of having sampled that same
                    // direction using BSDF sampling.
                    Float bsdf_pdf = bsdf->pdf(ctx, si, wo, active_e);
                    dr::masked(result, active_e) += clamp_contribution(
                        throughput * bsdf_val * mis_weight(ds.pdf, dr::select(ds.delta, 0.f, bsdf_pdf)) * emitted,
                        depth == 0u);
                }

                // ----------------------- BSDF sampling ----------------------
                auto [bs, bsdf_val] = bsdf->sample(ctx, si, sampler->next_1d(active_surface),
                                                   sampler->next_2d(active_surface), active_surface);
                bsdf_val = si.to_world_mueller(bsdf_val, -bs.wo, si.wi);

                Mask null = has_null ? bs.is_null() : Mask(false);
                active_surface &= depth_ok || null;
                dr::masked(throughput, active_surface) *= bsdf_val;
                dr::masked(eta, active_surface) *= bs.eta;

                Ray3f bsdf_ray                  = si.spawn_ray(si.to_world(bs.wo));
                dr::masked(ray, active_surface) = bsdf_ray;
                needs_intersection |= active_surface;

                Mask non_null_bsdf = active_surface && !null;
                m_controls.surface(ls.budgets, bs.sampled_type,
                                   non_null_bsdf, active_surface && null);
                dr::masked(depth, non_null_bsdf) += 1;
                if (m_controls.filter_glossy != 0.f)
                    dr::masked(ls.min_ray_pdf, non_null_bsdf) =
                        dr::minimum(ls.min_ray_pdf,
                            m_controls.history_pdf(bs.pdf, bs.is_delta()));

                UInt32 event = dr::select(has_flag(bs.sampled_type, BSDFFlags::Diffuse),
                                          UInt32(+RayMask::Diffuse), UInt32(+RayMask::Glossy));
                dr::masked(event, has_flag(bs.sampled_type, BSDFFlags::Transmission))
                    |= +RayMask::Transmission;
                dr::masked(ray_mask, non_null_bsdf) =
                    dr::select(bs.is_delta(), ray_mask & 0x3fu,
                               UInt32(+RayMask::Secondary)) | event;

                // update the last scatter PDF event if we encountered a non-null scatter event
                dr::masked(last_scatter_event, non_null_bsdf) = si;
                dr::masked(last_scatter_direction_pdf, non_null_bsdf) = bs.pdf;

                valid_ray |= non_null_bsdf;
                specular_chain |= non_null_bsdf && bs.is_delta();
                specular_chain &= !(active_surface && has_flag(bs.sampled_type, BSDFFlags::Smooth));
                act_null_scatter |= active_surface && null;
                Mask has_medium_trans                = active_surface && si.is_medium_transition();
                dr::masked(medium, has_medium_trans) = si.target_medium(ray.d);
            }
            active &= (active_surface | active_medium);
        },
        "Volpath integrator");

        return { ls.result, ls.valid_ray };
    }


    /// Samples an emitter in the scene and evaluates its attenuated contribution
    template <typename Interaction>
    std::tuple<Spectrum, DirectionSample3f>
    sample_emitter(const Interaction &ref_interaction, const Scene *scene,
                   Sampler *sampler, MediumPtr medium,
                   UInt32 channel, UInt32 bounce, Mask active) const {
        Spectrum transmittance(1.0f);

        auto [ds, emitter_val] = scene->sample_emitter_direction(
            ref_interaction, sampler->next_2d(active), false, active, bounce);
        dr::masked(emitter_val, ds.pdf == 0.f) = 0.f;
        active &= (ds.pdf != 0.f);

        if (dr::none_or<false>(active)) {
            return { emitter_val, ds };
        }

        Ray3f ray = ref_interaction.spawn_ray_to(ds);
        Float max_dist = ray.maxt;

        // Potentially escaping the medium if this is the current medium's boundary
        if constexpr (std::is_convertible_v<Interaction, SurfaceInteraction3f>)
            dr::masked(medium, ref_interaction.is_medium_transition()) =
                ref_interaction.target_medium(ray.d);

        Float total_dist = 0.f;
        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        Mask needs_intersection = true;
        DirectionSample3f dir_sample = ds;

        struct LoopState {
            Mask active;
            Ray3f ray;
            Float total_dist;
            Mask needs_intersection;
            MediumPtr medium;
            SurfaceInteraction3f si;
            Spectrum transmittance;
            DirectionSample3f dir_sample;
            Sampler* sampler;
            UInt32 panes = 0u;

            DRJIT_STRUCT(LoopState, active, ray, total_dist, \
                needs_intersection, medium, si, transmittance, \
                dir_sample, sampler, panes)
        } ls = {
            active,
            ray,
            total_dist,
            needs_intersection,
            medium,
            si,
            transmittance,
            dir_sample,
            sampler
        };

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [](const LoopState& ls) { return dr::detach(ls.active); },
            [this, scene, channel, max_dist](LoopState& ls) {

            Mask& active = ls.active;
            Ray3f& ray = ls.ray;
            Float& total_dist = ls.total_dist;
            Mask& needs_intersection = ls.needs_intersection;
            MediumPtr& medium = ls.medium;
            SurfaceInteraction3f& si = ls.si;
            Spectrum& transmittance = ls.transmittance;
            DirectionSample3f& dir_sample = ls.dir_sample;
            Sampler* sampler = ls.sampler;

            Float remaining_dist = max_dist - total_dist;
            ray.maxt = remaining_dist;
            active &= remaining_dist > 0.f;
            if (dr::none_or<false>(active))
                return;

            Mask escaped_medium = false;
            Mask active_medium  = active && (medium != nullptr);
            Mask active_surface = active && !active_medium;

            if (dr::any_or<true>(active_medium)) {
                Mask homogeneous = active_medium && medium->is_homogeneous();
                // Homogeneous shadow segments have a known survival probability.
                // Integrate the free-flight draw out of the estimator. Trace to
                // the next surface or emitter so each medium transition still
                // contributes its own exact optical depth. Keep the sampler
                // dimension and the heterogeneous tracking path unchanged.
                auto mei = medium->sample_interaction(
                    ray, sampler->next_1d(active_medium), channel, active_medium);
                dr::masked(mei.t, homogeneous) = dr::Infinity<Float>;
                Mask intersect = needs_intersection && active_medium;
                if (dr::any_or<true>(intersect))
                    dr::masked(si, intersect) = scene->ray_intersect(
                        ray, +RayFlags::Default, false,
                        +RayMask::Secondary | +RayMask::Shadow, intersect);

                dr::masked(mei.t, active_medium && (si.t < mei.t)) = dr::Infinity<Float>;
                needs_intersection &= !active_medium;

                Mask is_spectral = medium->has_spectral_extinction() && active_medium;
                Mask not_spectral = !is_spectral && active_medium;
                Mask attenuate = is_spectral || homogeneous;
                if (dr::any_or<true>(attenuate)) {
                    auto [tr, free_flight_pdf] = detail::shadow_flight_pdf(
                        mei, dr::minimum(remaining_dist, si.t));
                    Float tr_pdf = dr::select(homogeneous, 1.f,
                                              index_spectrum(free_flight_pdf, channel));
                    dr::masked(transmittance, attenuate) *= dr::select(tr_pdf > 0.f, tr / tr_pdf, 0.f);
                }

                // Handle exceeding the maximum distance by medium sampling
                dr::masked(total_dist, active_medium && (mei.t > remaining_dist) && mei.is_valid()) = dir_sample.dist;
                dr::masked(mei.t, active_medium && (mei.t > remaining_dist)) = dr::Infinity<Float>;

                escaped_medium = active_medium && !mei.is_valid();
                active_medium &= mei.is_valid();
                is_spectral &= active_medium;
                not_spectral &= active_medium;

                dr::masked(total_dist, active_medium) += mei.t;

                if (dr::any_or<true>(active_medium)) {
                    dr::masked(ray.o, active_medium)    = mei.p;
                    dr::masked(si.t, active_medium) = si.t - mei.t;

                    if (dr::any_or<true>(is_spectral))
                        dr::masked(transmittance, is_spectral) *= mei.sigma_n;
                    if (dr::any_or<true>(not_spectral))
                        dr::masked(transmittance, not_spectral) *= mei.sigma_n / mei.combined_extinction;
                }
            }

            // Handle interactions with surfaces
            Mask intersect = active_surface && needs_intersection;
            if (dr::any_or<true>(intersect))
                dr::masked(si, intersect)    = scene->ray_intersect(
                        ray, +RayFlags::Default, false,
                        +RayMask::Secondary | +RayMask::Shadow, intersect);
            needs_intersection &= !intersect;
            active_surface |= escaped_medium;
            dr::masked(total_dist, active_surface) += si.t;

            active_surface &= si.is_valid() && active && !active_medium;
            if (dr::any_or<true>(active_surface)) {
                // As in Scene::null_walk a shadow ray may cross exactly
                // this many panes, regardless of tracking collisions.
                if (m_controls.transparent >= 0) {
                    Mask exceeded = active_surface && ls.panes >= (uint32_t) m_controls.transparent;
                    dr::masked(transmittance, exceeded) = Spectrum(0.f);
                    ls.panes += dr::select(active_surface, 1u, 0u);
                }
                auto bsdf         = si.bsdf();
                Spectrum bsdf_val = bsdf->eval_null(si, active_surface);
                bsdf_val = si.to_world_mueller(bsdf_val, si.wi, si.wi);
                dr::masked(transmittance, active_surface) *= bsdf_val;
            }

            // Update the ray with new origin & t parameter
            dr::masked(ray, active_surface) = si.spawn_ray(ray.d);

            // Account for the rounding-related ray epsilon that Mitsuba
            // adds when spawning rays
            dr::masked(total_dist, active_surface) +=
                dr::detach(dr::dot(ray.o - si.p, ray.d));

            ray.maxt = remaining_dist;
            needs_intersection |= active_surface;

            // Continue tracing through scene if non-zero weights exist
            active &= (active_medium || active_surface) &&
                      dr::any(unpolarized_spectrum(transmittance) != 0.f);

            // If a medium transition is taking place: Update the medium pointer
            Mask has_medium_trans = active_surface && si.is_medium_transition();
            if (dr::any_or<true>(has_medium_trans)) {
                dr::masked(medium, has_medium_trans) = si.target_medium(ray.d);
            }
        },
        "Volpath integrator emitter sampling");

        return { ls.transmittance * emitter_val, dir_sample };
    }

    // =============================================================

    std::string to_string() const override {
        return tfm::format("VolumetricSimplePathIntegrator[\n"
                           "  max_depth = %i,\n"
                           "  rr_depth = %i,\n"
                           "  clamp_direct = %f,\n"
                           "  clamp_indirect = %f\n"
                           "]",
                           m_max_depth, m_rr_depth, m_clamp_direct,
                           m_clamp_indirect);
    }

    Float mis_weight(Float pdf_a, Float pdf_b) const {
        pdf_a *= pdf_a;
        pdf_b *= pdf_b;
        Float w = pdf_a / (pdf_a + pdf_b);
        return dr::select(dr::isfinite(w), w, 0.f);
    };

    CyclesPathControls<Float> m_controls;

    MI_DECLARE_CLASS(VolumetricPathIntegrator)
};

MI_EXPORT_PLUGIN(VolumetricPathIntegrator)
NAMESPACE_END(mitsuba)
