#include <mitsuba/core/ray.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/render/records.h>
#include "cycles_path.h"
#include "skin_path_transport.h"

#include <algorithm>
#include <optional>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _integrator-path:

Path tracer (:monosp:`path`)
----------------------------

.. pluginparameters::

 * - max_depth
   - |int|
   - Specifies the longest path depth in the generated output image (where -1
     corresponds to :math:`\infty`). A value of 1 will only render directly
     visible light sources. 2 will lead to single-bounce (direct-only)
     illumination, and so on. (Default: -1)

 * - transparent_max_depth
   - |int|
   - Optional budget for null crossings, separate from the number of
     scattering vertices. The default (-1) allows unlimited crossings.

 * - film_transparent
   - |bool|
   - Suppress camera views of the environment, including through null
     boundaries. Lighting and reflections still see it. Use an RGBA film
     to retain coverage. (Default: false)

 * - cycles_lobe_limits
   - |bool|
   - Enable the Cycles per-lobe path truncation controls below. These
     bias light transport and are disabled by default.

 * - diffuse_max_depth, glossy_max_depth, transmission_max_depth
   - |int|
   - Blender bounce counts for diffuse reflection, other reflection and
     non-null transmission respectively. Zero keeps direct light, -1
     leaves a lobe unlimited. Requires :monosp:`cycles_lobe_limits`.

 * - blur_glossy
   - |float|
   - Cycles-style roughness floor after scattering. Zero disables it.

 * - rr_depth
   - |int|
   - Specifies the path depth, at which the implementation will begin to use
     the *russian roulette* path termination criterion. For example, if set to
     1, then path generation may randomly cease after encountering directly
     visible surfaces. (Default: 5)

 * - clamp_direct
   - |float|
   - Upper limit on individual *direct* light contribution. Setting this
     parameter to a typical value (e.g., 3-10) will scale larger contributions
     to this limit and trade sampling variance for energy loss.
     A value of zero disables the clamp. (Default: 0)

 * - clamp_indirect
   - |float|
   - Similar to the above, but for *indirect* contributions. (Default: 0)

This integrator implements a basic path tracer and is a **good default choice**
when there is no strong reason to prefer another method.

To use the path tracer appropriately, it is instructive to know roughly how
it works: its main operation is to trace many light paths using *random walks*
starting from the sensor. A single random walk is shown below, which entails
casting a ray associated with a pixel in the output image and searching for
the first visible intersection. A new direction is then chosen at the intersection,
and the ray-casting step repeats over and over again (until one of several
stopping criteria applies).

.. image:: ../../resources/data/docs/images/integrator/integrator_path_figure.png
    :width: 95%
    :align: center

At every intersection, the path tracer tries to create a connection to
the light source in an attempt to find a *complete* path along which
light can flow from the emitter to the sensor. This of course only works
when there is no occluding object between the intersection and the emitter.

This directly translates into a category of scenes where a path tracer can be
expected to produce reasonable results: this is the case when the emitters are
easily "accessible" by the contents of the scene. For instance, an interior
scene that is lit by an area light will be considerably harder to render when
this area light is inside a glass enclosure (which effectively counts as an
occluder).

Like the :ref:`direct <integrator-direct>` plugin, the path tracer internally
relies on multiple importance sampling to combine BSDF and emitter samples. The
main difference in comparison to the former plugin is that it considers light
paths of arbitrary length to compute both direct and indirect illumination.

.. note:: This integrator does not handle participating media

.. tabs::
    .. code-tab::  xml
        :name: path-integrator

        <integrator type="path">
            <integer name="max_depth" value="8"/>
        </integrator>

    .. code-tab:: python

        'type': 'path',
        'max_depth': 8

 */

template <typename Float, typename Spectrum>
class PathIntegrator : public MonteCarloIntegrator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(MonteCarloIntegrator, m_max_depth, m_rr_depth,
                   m_clamp_direct, m_clamp_indirect, clamp_contribution)
    MI_IMPORT_TYPES(Scene, Sampler, Medium, Emitter, EmitterPtr, BSDF, BSDFPtr, Shape, ShapePtr)

    PathIntegrator(const Properties &props) : Base(props), m_controls(props, false) {
        if (props.has_property("skin_owner")) {
            if constexpr (owner_local_skin) {
                uint32_t count = props.get<uint32_t>("skin_owner_count", 1u);
                if (!count || count > props.size())
                    Throw("Invalid number of Skin path owners");
                m_skin.reserve(count);
                for (uint32_t i = 0; i < count; ++i)
                    m_skin.emplace_back(props, i ? "_" + std::to_string(i) : std::string());
            } else {
                Throw("Owner-local Skin requires CUDA RGB");
            }
        }
        ScalarFloat reg_r0 = props.get<ScalarFloat>("regularize_roughness", 0.f);
        if (reg_r0 < 0.f)
            Throw("PathIntegrator: regularize_roughness must be non-negative (0 "
                  "disables regularization); got %f", reg_r0);
        ScalarFloat reg_lambda = props.get<ScalarFloat>("regularize_decay", 1.f / 6.f);
        if (reg_lambda <= 0.f || reg_lambda >= 0.5f)
            Throw("PathIntegrator: regularize_decay must lie in the open interval "
                  "(0, 0.5) -- the consistency condition for a 2D angular "
                  "mollification, O(n^{-1/2}) < r_n < O(1) (Kaplanyan & Dachsbacher "
                  "2013, Eq. 6); got %f", reg_lambda);
        m_regularize_enabled = reg_r0 != 0.f;
        m_regularize_r0 = reg_r0;
        m_regularize_lambda = reg_lambda;
    }

    bool supports_shadowless_emitters() const override { return true; }
    bool supports_nee_bounce_limits() const override { return true; }
    bool supports_owner_local_skin() const override { return owner_local_skin; }
    bool supports_multiple_skin_owners() const override { return owner_local_skin; }

    std::pair<Spectrum, Bool> sample(const Scene *scene,
                                     Sampler *sampler,
                                     const Ray3f &ray_,
                                     const Medium *medium,
                                     Bool active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::SamplingIntegratorSample, active);

        if (unlikely(m_max_depth == 0))
            return { 0.f, false };

        // --------------------- Configure loop state ----------------------

        Ray3f ray                     = ray_;
        Spectrum throughput           = 1.f;
        Spectrum result               = 0.f;
        Float eta                     = 1.f;
        PreliminaryIntersection3f pi  = dr::zeros<PreliminaryIntersection3f>();
        Mask valid_ray                = false;
        BSDFContext bsdf_ctx;
        using OwnerTable = std::conditional_t<owner_local_skin, typename SkinTransport::Owners, bool>;
        OwnerTable skin_owners = [&]() -> OwnerTable {
            if constexpr (owner_local_skin) {
                if (!m_skin.empty() && medium)
                    Throw("Owner-local Skin requires a vacuum exterior");
                return OwnerTable(scene, m_skin);
            } else {
                return false;
            }
        }();

        // Null tests fold to literals in scenes without null shapes
        bool has_null = scene->has_null_shapes();
        const auto &emitters = scene->emitters();
        const Emitter *finite_disk = scene->finite_directional_disk();

        bool track_emitter_origin = has_null && std::any_of(
            emitters.begin(), emitters.end(), [](const Emitter *emitter) {
                return has_flag(emitter->flags(), EmitterFlags::DistanceFalloff);
            });

        // State of the last scattering vertex of the path. Null crossings
        // are not path vertices and leave it unchanged.
        struct Vertex {
            Interaction3f si;
            Float bsdf_pdf;
            Bool bsdf_delta;
            UInt32 depth;
            UInt32 ray_mask;
            DRJIT_STRUCT(Vertex, si, bsdf_pdf, bsdf_delta, depth, ray_mask)
        } vertex = { dr::zeros<Interaction3f>(), 1.f, true, 0,
                     +RayMask::Primary | +RayMask::Camera };

        /* Consistent regularization: THIS sample's roughness floor,
           r0 * n^{-lambda} with n the 1-BASED per-pixel sample index (Kaplanyan &
           Dachsbacher 2013, Sect. 5.1, decayed in roughness space as in Weier et
           al. 2021, Sect. 4.2 -- see the constructor). Constant along the path (one
           lane is one sample) but per-LANE, not per-render: the megakernel launches
           every sample of a pixel as its own lane of one wavefront, so the index
           must come from the sampler's own per-lane bookkeeping
           (`current_sample_index`, which also folds in the pass counter when spp is
           split across passes) rather than from any scalar loop variable. Computed
           once here and captured read-only by the loop body, like `ray_`. */
        Float reg_alpha = 0.f;
        if (m_regularize_enabled)
            reg_alpha = m_regularize_r0 *
                        dr::pow(Float(sampler->current_sample_index()) + 1.f,
                                -m_regularize_lambda);

        // Set up a Dr.Jit loop. This optimizes away to a normal loop in scalar
        // mode, and it generates either a megakernel (default) or
        // wavefront-style renderer in JIT variants. This can be controlled by
        // passing the '-W' command line flag to the mitsuba binary or
        // enabling/disabling the JitFlag.LoopRecord bit in Dr.Jit.
        struct LoopState {
            Ray3f ray;
            PreliminaryIntersection3f pi;
            Spectrum throughput;
            Spectrum result;
            Float eta;
            Mask valid_ray;
            Vertex vertex;
            Bool active;
            Sampler* sampler;
            Point3f emitter_origin;
            Float min_ray_pdf = dr::Infinity<Float>;
            typename CyclesPathControls<Float>::State budgets = { };

            DRJIT_STRUCT(LoopState, ray, pi, throughput, result, eta,
                         valid_ray, vertex, active, sampler, emitter_origin, min_ray_pdf, budgets)
        } ls = {
            ray,
            pi,
            throughput,
            result,
            eta,
            valid_ray,
            vertex,
            active,
            sampler,
            track_emitter_origin ? ray.o : Point3f(0.f)
        };

        // First bounce is usually coherent - don't reorder threads. The
        // camera mask hides emitters marked as invisible.
        ls.pi = scene->ray_intersect_preliminary_surface_path(
            ls.ray, /* coherent = */ true, +RayMask::Primary | +RayMask::Camera,
            ls.active);

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [](const LoopState& ls) { return ls.active; },
            [this, scene, bsdf_ctx, has_null, track_emitter_origin, reg_alpha, &skin_owners, finite_disk](LoopState& ls) {

            // dr::while_loop implicitly masks all code in the loop using the
            // 'active' flag, so there is no need to pass it to every function

            // Fill out all information of the interaction
            SurfaceInteraction3f si = scene->compute_surface_interaction(
                ls.ray, ls.pi, +RayFlags::Default);
            si.ray_mask = ls.vertex.ray_mask;

            // The first scattering vertex is untouched. Null events leave
            // the PDF bound and previous MIS vertex unchanged.
            if (m_controls.filter_glossy != 0.f) {
                Float pdf = m_controls.filter_glossy * ls.min_ray_pdf;
                si.min_alpha = .5f * dr::safe_sqrt(1.f - pdf);
            }

            // Raise the floor only after a real scatter, leaving direct
            // views through any number of null panes unaffected.
            if (m_regularize_enabled)
                dr::masked(si.min_alpha, ls.min_ray_pdf < dr::Infinity<Float>) =
                    dr::maximum(si.min_alpha, reg_alpha);

            // ---------------------- Direct emission ----------------------

            // The emitter lookup uses the mask of the ray that produced 'si'
            EmitterPtr emitter = si.emitter(scene, ls.vertex.ray_mask);
            // A specular reflection can retain camera visibility. A real
            // path vertex, unlike a null crossing, ends camera transparency.
            if (m_controls.film_transparent)
                emitter = dr::select(!si.is_valid() && ls.vertex.depth == 0u,
                                     EmitterPtr(nullptr), emitter);
            if (!m_controls.film_transparent)
                ls.valid_ray |= emitter != nullptr;

            if (dr::any_or<true>(emitter != nullptr)) {
                DirectionSample3f ds(scene, si, ls.vertex.si,
                                     ls.vertex.ray_mask);
                Float em_pdf = 0.f;

                if (dr::any_or<true>(!ls.vertex.bsdf_delta))
                    em_pdf = scene->pdf_emitter_direction(ls.vertex.si, ds,
                                                          !ls.vertex.bsdf_delta);

                // Compute MIS weight for emitter sample from previous bounce
                Float mis_bsdf = mis_weight(ls.vertex.bsdf_pdf, em_pdf);

                Spectrum emitted;
                if (track_emitter_origin) {
                    SurfaceInteraction3f emitter_si = si;
                    // Cycles keeps the ray origin through transparent crossings.
                    // Remap only the emitter's distance, leaving the
                    // intersection, BSDF and MIS reference unchanged.
                    Mask historical_segment = dr::any(ls.emitter_origin != ls.ray.o);
                    Mask distance_falloff = has_flag(emitter->flags(), EmitterFlags::DistanceFalloff);
                    dr::masked(emitter_si.t, historical_segment && distance_falloff) =
                        dr::norm(si.p - ls.emitter_origin);
                    emitted = emitter->eval(emitter_si);
                } else {
                    emitted = emitter->eval(si);
                }

                // A geometric emitter can be on a clear, null surface.
                // On transparent film the surface BSDF controls coverage
                // unless this hit actually contributes visible emission.
                if (m_controls.film_transparent)
                    ls.valid_ray |= (emitter != nullptr) &&
                                    dr::any(unpolarized_spectrum(emitted) != 0.f);

                // Accumulate and potentially clamp outliers
                ls.result += clamp_contribution(
                    ls.throughput * (emitted * mis_bsdf),
                    /* direct = */ ls.vertex.depth <= 1);
            }

            // A finite disk is an additional miss contributor. The authored
            // World has its own emission and its own competing light PDF.
            if (finite_disk) {
                // Transparent crossings preserve camera visibility. A real
                // specular reflection can preserve the acceleration mask but
                // still ends the camera segment.
                uint32_t visibility = (uint32_t) finite_disk->visibility();
                Mask camera_segment = ls.vertex.depth == 0u;
                Mask visible = dr::select(
                    camera_segment,
                    Mask((visibility & (uint32_t) ShapeVisibility::Primary) != 0u),
                    Mask((visibility & (uint32_t) ShapeVisibility::Secondary) != 0u));
                Mask miss = ls.active && !si.is_valid() && visible;
                if (m_controls.film_transparent)
                    miss &= ls.vertex.depth != 0u;
                DirectionSample3f ds = dr::zeros<DirectionSample3f>();
                ds.d = ls.ray.d;
                ds.time = ls.ray.time;
                ds.emitter = const_cast<Emitter *>(finite_disk);
                Float light_pdf = scene->pdf_emitter_direction(
                    ls.vertex.si, ds, miss && !ls.vertex.bsdf_delta);
                Interaction3f disk_ref = ls.vertex.si;
                if constexpr (is_spectral_v<Spectrum>)
                    disk_ref.wavelengths = ls.ray.wavelengths;
                Spectrum radiance = finite_disk->eval_direction(disk_ref, ds, miss);
                Float mis = mis_weight(ls.vertex.bsdf_pdf, light_pdf);
                Spectrum contribution = clamp_contribution(
                    ls.throughput * (radiance * mis), /* direct = */ ls.vertex.depth <= 1);
                dr::masked(ls.result, miss) += contribution;
                ls.valid_ray |= miss && dr::any(unpolarized_spectrum(radiance) != 0.f);
            }

            if (dr::none_or<false>(si.is_valid())) {
                ls.active = false;
                return; // early exit for scalar mode
            }

            BSDFPtr bsdf = si.bsdf();
            UInt32 bsdf_flags = bsdf->flags();

            // Continue tracing the path at this point? Null crossings don't
            // count when checking for the max_depth cutoff.
            Bool depth_ok  = ls.vertex.depth + 1 < m_max_depth && !ls.budgets.stop_scattering,
                 can_cross = has_null ? has_flag(bsdf_flags, BSDFFlags::Null)
                                      : Mask(false),
                 active_next = si.is_valid() && !ls.budgets.stop_next && (depth_ok || can_cross);
            if (m_controls.film_transparent)
                ls.valid_ray |= si.is_valid() && !can_cross;

            if (dr::none_or<false>(active_next)) {
                ls.active = false;
                return; // early exit for scalar mode
            }

            bool limited = has_null && m_controls.transparent >= 0;
            Mask mixed_entry = false;
            Float surface_probability = 1.f;
            typename SkinTransport::Exit skin_exit = {
                dr::zeros<SurfaceInteraction3f>(), 0.f, 0.f, false
            };
            if constexpr (owner_local_skin) {
                if (skin_owners.size) {
                    using SkinColor = typename SkinTransport::Color;
                    Mask entry = active_next && depth_ok && ls.pi.instance_index == 0u;
                    auto config = skin_owners.lookup(si.shape, entry);
                    Mask take_skin = entry;
                    SkinColor layer(1.f);
                    Float skin_probability = 1.f;
                    if (skin_owners.any_mixed) {
                        mixed_entry = entry && (config.options & SkinTransport::MixedSpecular) != 0u;
                        auto [attenuation, p_skin, p_surface] = bsdf->skin_mixture(si, mixed_entry);
                        dr::masked(layer, mixed_entry) = SkinColor(attenuation);
                        dr::masked(skin_probability, mixed_entry) = p_skin;

                        // The glossy light sample is at the entry, regardless
                        // of which continuation the closure picker will draw.
                        Mask active_light = mixed_entry && p_surface > 0.f &&
                                            has_flag(bsdf_flags, BSDFFlags::Smooth);
                        if (dr::any_or<true>(active_light)) {
                            auto [light, weight] = scene->sample_emitter_direction(
                                si, ls.sampler->next_2d(active_light), false, active_light,
                                ls.vertex.depth);
                            active_light &= light.pdf != 0.f;
                            Vector3f out = si.to_local(light.d);
                            auto [value, pdf] = bsdf->eval_pdf(bsdf_ctx, si, out, active_light);
                            Float competing = scene->emitter_competing_bsdf_pdf(
                                light, pdf * p_surface);
                            Float mis = dr::select(light.delta, 1.f, mis_weight(light.pdf, competing));
                            Spectrum tr = scene->emitter_transmittance(
                                si, light, active_light, limited ? m_controls.transparent : -1);
                            dr::masked(ls.result, active_light) += clamp_contribution(
                                ls.throughput * (value * weight * tr * mis),
                                ls.vertex.depth == 0);
                        }

                        take_skin &= !mixed_entry ||
                                     (ls.sampler->next_1d(mixed_entry) >= p_surface && p_skin > 0.f);
                        Mask take_surface = mixed_entry && !take_skin && p_surface > 0.f;
                        active_next &= !mixed_entry || take_skin || take_surface;
                        surface_probability = dr::select(take_surface, p_surface, Float(1.f));
                    }
                    skin_exit = SkinTransport::walk(scene, ls.sampler, ls.ray, ls.pi, si,
                                                    skin_owners, config, SkinColor(ls.throughput),
                                                    layer, skin_probability, take_skin);
                    active_next &= !take_skin || skin_exit.escaped;
                    dr::masked(si, skin_exit.escaped) = skin_exit.si;
                    dr::masked(ls.throughput, skin_exit.escaped) = Spectrum(skin_exit.throughput);
                }
            }

            // ---------------------- Emitter sampling ----------------------

            // Defer the shadow query until after BSDF evaluation. Keep the
            // sampled direction, PDFs, and transmittance tests identical.
            constexpr bool single_wavelength = is_spectral_v<Spectrum> &&
                dr::size_v<Spectrum> == 1 && !is_polarized_v<Spectrum>;
            constexpr bool defer_visibility =
                dr::is_cuda_v<Float> && (is_rgb_v<Spectrum> || single_wavelength);
            Mask active_em = active_next && depth_ok &&
                             ((!mixed_entry && has_flag(bsdf_flags, BSDFFlags::Smooth)) ||
                              skin_exit.escaped);

            DirectionSample3f ds = dr::zeros<DirectionSample3f>();
            Spectrum em_weight = dr::zeros<Spectrum>();
            Vector3f wo = dr::zeros<Vector3f>();

            if (dr::any_or<true>(active_em)) {
                // Sample the emitter. The sample is detached, and its weight
                // is attached to the emitter and to the motion of 'si'.
                std::tie(ds, em_weight) = scene->sample_emitter_direction(
                    si, ls.sampler->next_2d(), !defer_visibility && !limited, active_em,
                    ls.vertex.depth);
                active_em &= (ds.pdf != 0.f);
                if constexpr (!defer_visibility) {
                    if (limited && dr::any_or<true>(active_em)) {
                        Spectrum tr = scene->emitter_transmittance(
                            si, ds, active_em, m_controls.transparent);
                        active_em &= dr::any(unpolarized_spectrum(tr) != 0.f);
                        em_weight *= tr;
                    }
                }

                wo = si.to_local(ds.d);
            }

            // ------ Evaluate BSDF * cos(theta) and sample direction -------

            Float sample_1 = ls.sampler->next_1d();
            Point2f sample_2 = ls.sampler->next_2d();

            auto [bsdf_val, bsdf_pdf, bsdf_sample, bsdf_weight]
                = bsdf->eval_pdf_sample(bsdf_ctx, si, wo, sample_1, sample_2,
                                        active_next && !skin_exit.escaped);

            if constexpr (owner_local_skin) {
                if (skin_owners.size) {
                    if (skin_owners.any_mixed) {
                        // Sampling is conditional on selecting the BSDF.
                        bsdf_sample.pdf *= surface_probability;
                        bsdf_weight /= surface_probability;
                    }
                    auto [value, pdf] = SkinTransport::eval(skin_exit, ds.d);
                    auto [sample, weight] = SkinTransport::sample(skin_exit, sample_2, skin_exit.escaped);
                    dr::masked(bsdf_val, skin_exit.escaped) = Spectrum(value);
                    dr::masked(bsdf_pdf, skin_exit.escaped) = pdf;
                    dr::masked(bsdf_sample, skin_exit.escaped) = sample;
                    dr::masked(bsdf_weight, skin_exit.escaped) = weight;
                }
            }

            // --------------- Emitter sampling contribution ----------------

            if (dr::any_or<true>(active_em)) {
                bsdf_val = si.to_world_mueller(bsdf_val, -wo, si.wi);

                // Compute the MIS weight
                Float competing_pdf = scene->emitter_competing_bsdf_pdf(ds, bsdf_pdf);
                Float mis_em =
                    dr::select(ds.delta, 1.f, mis_weight(ds.pdf, competing_pdf));

                if constexpr (defer_visibility) {
                    Interaction3f shadow_ref = si;
                    if constexpr (owner_local_skin) {
                        if (skin_owners.any_shadow_offset)
                            SkinTransport::offset_shadow_reference(
                                shadow_ref, skin_exit, ds.d, skin_owners.any_shadow_frame, active_em);
                    }
                    Spectrum tr = scene->emitter_transmittance(
                        shadow_ref, ds, active_em, limited ? m_controls.transparent : -1);
                    active_em &= dr::any(unpolarized_spectrum(tr) != 0.f);
                    em_weight *= tr;
                }

                // Accumulate and potentially clamp outliers
                dr::masked(ls.result, active_em) += clamp_contribution(
                    ls.throughput * (bsdf_val * em_weight * mis_em),
                    ls.vertex.depth == 0);
            }

            // ---------------------- BSDF sampling ----------------------

            bsdf_weight = si.to_world_mueller(bsdf_weight, -bsdf_sample.wo, si.wi);

            ls.ray = si.spawn_ray(si.to_world(bsdf_sample.wo));

            // A null crossing is not a path vertex
            Mask scattered = has_null ? !bsdf_sample.is_null() : Mask(true);
            if (track_emitter_origin)
                dr::masked(ls.emitter_origin, scattered) = ls.ray.o;

            // When the path tracer is differentiated, we must be careful that
            // the generated Monte Carlo samples are detached (i.e. don't track
            // derivatives) to avoid bias resulting from the combination of moving
            // samples and discontinuous visibility. We need to re-evaluate the
            // BSDF differentiably with the detached sample in that case. A
            // null crossing keeps the attached weight of the null lobe.
            if (dr::grad_enabled(ls.ray)) {
                ls.ray = dr::detach(ls.ray);

                // Recompute 'wo' to propagate derivatives to cosine term
                Vector3f wo_2 = si.to_local(ls.ray.d);
                auto [bsdf_val_2, bsdf_pdf_2] =
                    bsdf->eval_pdf(bsdf_ctx, si, wo_2,
                                   active_next && scattered && !skin_exit.escaped);
                bsdf_weight[bsdf_pdf_2 > 0.f && scattered && !skin_exit.escaped] =
                    bsdf_val_2 / dr::detach(bsdf_pdf_2 * surface_probability);
            }

            // ------ Update loop variables based on current interaction ------

            ls.throughput *= bsdf_weight;
            ls.eta *= bsdf_sample.eta;

            m_controls.surface(ls.budgets, bsdf_sample.sampled_type,
                               active_next && scattered, active_next && !scattered);
            // Both roughness controls use this history. Null events do not
            // make a directly visible surface an indirect scattering vertex.
            if (m_controls.filter_glossy != 0.f || m_regularize_enabled)
                dr::masked(ls.min_ray_pdf, scattered && active_next) =
                    dr::minimum(ls.min_ray_pdf,
                        m_controls.history_pdf(bsdf_sample.pdf, bsdf_sample.is_delta()));

            ls.valid_ray |= scattered && si.is_valid();
            UInt32 event = dr::select(
                has_flag(bsdf_sample.sampled_type, BSDFFlags::Diffuse),
                UInt32(+RayMask::Diffuse), UInt32(+RayMask::Glossy));
            dr::masked(event, has_flag(bsdf_sample.sampled_type, BSDFFlags::Transmission))
                |= +RayMask::Transmission;
            dr::masked(ls.vertex, scattered) = Vertex{
                Interaction3f(si), bsdf_sample.pdf,
                bsdf_sample.is_delta(),
                ls.vertex.depth + 1,
                // A specular event leaves the visibility class unchanged
                dr::select(bsdf_sample.is_delta(), ls.vertex.ray_mask & 0x3fu,
                           UInt32(+RayMask::Secondary)) | event };

            // -------------------- Stopping criterion ---------------------

            Float throughput_max = dr::max(unpolarized_spectrum(ls.throughput));

            Float rr_prob = dr::minimum(throughput_max * dr::square(ls.eta), .95f);
            Mask rr_active = ls.vertex.depth >= m_rr_depth,
                 rr_continue = ls.sampler->next_1d() < rr_prob;

            // Differentiable variants of the renderer require the russian
            // roulette sampling weight to be detached to avoid bias. This is a
            // no-op in non-differentiable variants.
            ls.throughput[rr_active] *= dr::rcp(dr::detach(rr_prob));

            ls.active = active_next && (depth_ok || !scattered) &&
                        (!rr_active || rr_continue) && (throughput_max != 0.f);

            // Reorder threads based on the shape they hit.
            ls.pi = scene->ray_intersect_preliminary_surface_path(
                ls.ray, /* coherent = */ false, ls.vertex.ray_mask, ls.active,
                /* reorder = */ jit_flag(JitFlag::LoopRecord));
        });

        return {
            /* spec  = */ dr::select(ls.valid_ray, ls.result, 0.f),
            /* valid = */ ls.valid_ray
        };
    }

    // =============================================================

    std::string to_string() const override {
        return tfm::format("PathIntegrator[\n"
            "  max_depth = %u,\n"
            "  rr_depth = %u,\n"
            "  clamp_direct = %f,\n"
            "  clamp_indirect = %f\n"
            "]", m_max_depth, m_rr_depth, m_clamp_direct, m_clamp_indirect);
    }

    static constexpr bool owner_local_skin =
        dr::is_cuda_v<Float> && is_rgb_v<Spectrum> && !is_polarized_v<Spectrum>;
    using SkinTransport = SkinPathTransport<Float, Spectrum>;
    std::vector<SkinTransport> m_skin;
    CyclesPathControls<Float> m_controls;
    ScalarFloat m_regularize_r0 = 0.f;
    ScalarFloat m_regularize_lambda = 1.f / 6.f;
    bool m_regularize_enabled = false;

    /// Compute a multiple importance sampling weight using the power heuristic
    Float mis_weight(Float pdf_a, Float pdf_b) const {
        pdf_a *= pdf_a;
        pdf_b *= pdf_b;
        Float w = pdf_a / (pdf_a + pdf_b);
        return dr::detach(dr::select(dr::isfinite(w), w, 0.f));
    }

    MI_DECLARE_CLASS(PathIntegrator)
};

MI_EXPORT_PLUGIN(PathIntegrator)
NAMESPACE_END(mitsuba)
