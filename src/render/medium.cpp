#include <mitsuba/core/plugin.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/render/medium.h>
#include <mitsuba/render/phase.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/texture.h>
#include <mitsuba/render/volume.h>

NAMESPACE_BEGIN(mitsuba)

MI_VARIANT Medium<Float, Spectrum>::Medium()
    : JitObject<Medium>(""),
      m_is_homogeneous(false),
      m_has_spectral_extinction(true) {
}

MI_VARIANT Medium<Float, Spectrum>::Medium(const Properties &props)
    : JitObject<Medium>(props.id()) {
    for (auto &prop : props.objects()) {
        if (PhaseFunction *phase = prop.try_get<PhaseFunction>()) {
            if (m_phase_function)
                Throw("Only a single phase function can be specified per medium");
            m_phase_function = phase;
        }
    }
    if (!m_phase_function) {
        // Create a default isotropic phase function
        m_phase_function =
            PluginManager::instance()->create_object<PhaseFunction>(Properties("isotropic"));
    }

    m_sample_emitters = props.get<bool>("sample_emitters", true);
}

MI_VARIANT Medium<Float, Spectrum>::~Medium() { }

MI_VARIANT void Medium<Float, Spectrum>::traverse(TraversalCallback *cb) {
    cb->put("phase_function", m_phase_function, ParamFlags::Differentiable);
    if (m_emission) {
        cb->put("emission", m_emission, ParamFlags::Differentiable);
        cb->put("emission_scale", m_emission_scale, ParamFlags::NonDifferentiable);
    }
}

MI_VARIANT void Medium<Float, Spectrum>::configure_emission(const Properties &props) {
    if (!props.has_property("emission"))
        return;

    m_emission_scale = props.get<ScalarFloat>("emission_scale", 1.f);
    if (!std::isfinite(m_emission_scale) || m_emission_scale < 0.f)
        Throw("emission_scale must be finite and nonnegative.");
    if (m_is_homogeneous) {
        m_emission = props.get_unbounded_surface_field<Field>("emission");
        if (m_emission->is_spatially_varying())
            Throw("A homogeneous emitter requires constant emission.");
    } else {
        m_emission = props.get_volume_field<Field>("emission");
    }
    if constexpr (is_spectral_v<Spectrum>)
        require_field_spectral_evaluable(m_emission.get(), "emission");
}

MI_VARIANT typename Medium<Float, Spectrum>::UnpolarizedSpectrum
Medium<Float, Spectrum>::eval_emission(const MediumInteraction3f &mi, Mask active) const {
    if (!m_emission)
        return 0.f;
    if (m_is_homogeneous) {
        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        si.wavelengths = mi.wavelengths;
        si.time = mi.time;
        return (m_emission->eval(si, active) * m_emission_scale) & active;
    }
    return (m_emission->eval(mi, active) * m_emission_scale) & active;
}

MI_VARIANT typename Medium<Float, Spectrum>::UnpolarizedSpectrum
Medium<Float, Spectrum>::segment_emission(const MediumInteraction3f &mi, Float distance,
                                          Mask active) const {
    if (!m_emission)
        return 0.f;
    auto source = eval_emission(mi, active);
    auto rate = mi.combined_extinction;
    if (!m_is_homogeneous) {
        // The heterogeneous plugin uses one scalar tracking rate for all
        // channels. Score every potential collision, including null events,
        // before applying the free-flight or scatter weights. The event
        // density supplies the transmittance and one factor of the rate.
        return dr::select(mi.is_valid() && active, source / rate, 0.f);
    }

    // Exact integral up to the *surface*, even if a nearer scattering
    // event was sampled. The linear limit handles clear RGB channels.
    auto tau = dr::select(rate > 0.f, rate * distance, 0.f);
    auto short_path = distance * (1.f - tau * (.5f - tau * (1.f / 6.f - tau / 24.f)));
    auto long_path = (1.f - dr::exp(-tau)) / dr::select(rate > 0.f, rate, 1.f);
    auto length = dr::select(tau < .02f, short_path, long_path);
    return dr::select(source != 0.f, source * length, 0.f) & active;
}

MI_VARIANT
typename Medium<Float, Spectrum>::MediumInteraction3f
Medium<Float, Spectrum>::sample_interaction(const Ray3f &ray, Float sample,
                                            UInt32 channel, Mask active) const {
    MI_MASKED_FUNCTION(ProfilerPhase::MediumSample, active);

    // initialize basic medium interaction fields
    MediumInteraction3f mei = dr::zeros<MediumInteraction3f>();
    mei.wi          = -ray.d;
    mei.sh_frame    = Frame3f(mei.wi);
    mei.time        = ray.time;
    mei.wavelengths = ray.wavelengths;

    auto [aabb_its, mint, maxt] = intersect_aabb(ray);
    aabb_its &= (dr::isfinite(mint) || dr::isfinite(maxt));
    active &= aabb_its;
    dr::masked(mint, !active) = 0.f;
    dr::masked(maxt, !active) = dr::Infinity<Float>;

    mint = dr::maximum(0.f, mint);
    maxt = dr::minimum(ray.maxt, maxt);

    auto combined_extinction = get_majorant(mei, active);
    Float m                  = combined_extinction[0];
    if constexpr (is_rgb_v<Spectrum>) { // Handle RGB rendering
        dr::masked(m, channel == 1u) = combined_extinction[1];
        dr::masked(m, channel == 2u) = combined_extinction[2];
    } else {
        DRJIT_MARK_USED(channel);
    }

    Float sampled_t = dr::select(m > 0.f, mint - dr::log(1 - sample) / dr::select(m > 0.f, m, 1.f),
                                 dr::Infinity<Float>);
    Mask valid_mi   = active && m > 0.f && (sampled_t <= maxt);
    mei.t           = dr::select(valid_mi, sampled_t, dr::Infinity<Float>);
    mei.p           = ray(dr::select(valid_mi, sampled_t, 0.f));
    mei.medium      = this;
    mei.mint        = mint;

    std::tie(mei.sigma_s, mei.sigma_n, mei.sigma_t) =
        get_scattering_coefficients(mei, valid_mi);
    mei.combined_extinction = combined_extinction;
    return mei;
}

MI_VARIANT
std::pair<typename Medium<Float, Spectrum>::UnpolarizedSpectrum,
          typename Medium<Float, Spectrum>::UnpolarizedSpectrum>
Medium<Float, Spectrum>::transmittance_eval_pdf(const MediumInteraction3f &mi,
                                                const SurfaceInteraction3f &si,
                                                Mask active) const {
    MI_MASKED_FUNCTION(ProfilerPhase::MediumEvaluate, active);

    Float t      = dr::minimum(mi.t, si.t) - mi.mint;
    UnpolarizedSpectrum tr  = dr::exp(dr::select(mi.combined_extinction != 0.f,
                                                -t * mi.combined_extinction, 0.f));
    UnpolarizedSpectrum pdf = dr::select(!mi.is_valid() || si.t < mi.t, tr, tr * mi.combined_extinction);
    return { tr, pdf };
}

MI_IMPLEMENT_TRAVERSE_CB(Medium, Object)
MI_INSTANTIATE_CLASS(Medium)
NAMESPACE_END(mitsuba)
