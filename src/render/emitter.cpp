#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/endpoint.h>
#include <mitsuba/render/shape.h>

NAMESPACE_BEGIN(mitsuba)

MI_VARIANT Emitter<Float, Spectrum>::Emitter(const Properties &props)
    : Base(props, ObjectType::Emitter) {
    m_sampling_weight = props.get<ScalarFloat>("sampling_weight", 1.f);
    m_cast_shadow = props.get<bool>("cast_shadow", true);
    m_nee_only = props.get<bool>("nee_only", false);
    m_max_nee_bounces = props.get<int32_t>("max_nee_bounces", -1);
    if (m_max_nee_bounces < -1)
        Throw("'max_nee_bounces' must be -1 or a nonnegative integer.");
    m_visibility = parse_visibility(
        props.get<std::string_view>("visibility", "all"));
}

MI_VARIANT std::pair<typename Emitter<Float, Spectrum>::DirectionSample3f, Spectrum>
Emitter<Float, Spectrum>::sample_direction_at_bounce(
    const Interaction3f &ref, const Point2f &sample, UInt32 bounce, Mask active) const {
    if (m_max_nee_bounces < 0)
        return this->sample_direction(ref, sample, active);

    active &= bounce <= (uint32_t) m_max_nee_bounces;
    if (dr::none_or<false>(active))
        return { dr::zeros<DirectionSample3f>(), Spectrum(0.f) };

    auto [ds, value] = this->sample_direction(ref, sample, active);
    dr::masked(ds.pdf, !active) = 0.f;
    return { ds, dr::select(active, value, Spectrum(0.f)) };
}

MI_VARIANT void Emitter<Float, Spectrum>::traverse(TraversalCallback *cb) {
    cb->put("sampling_weight", m_sampling_weight, ParamFlags::NonDifferentiable);
}

MI_VARIANT void Emitter<Float, Spectrum>::parameters_changed(const std::vector<std::string> &keys) {
    set_dirty(true);
    Base::parameters_changed(keys);
}

MI_INSTANTIATE_CLASS(Emitter)
NAMESPACE_END(mitsuba)
