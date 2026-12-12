#include <mitsuba/render/sensor.h>

#include <mitsuba/core/plugin.h>
#include <mitsuba/core/string.h>
#include <mitsuba/core/logger.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/sampler.h>

NAMESPACE_BEGIN(mitsuba)

// =============================================================================
// Sensor interface
// =============================================================================

MI_VARIANT Sensor<Float, Spectrum>::Sensor(const Properties &props) : Base(props, ObjectType::Sensor) {
    m_shutter_open      = props.get<ScalarFloat>("shutter_open", 0.f);
    m_shutter_open_time = props.get<ScalarFloat>("shutter_close", 0.f) - m_shutter_open;
    m_jitter            = props.get<bool>("jitter", true);
    m_cone_scale        = props.get<ScalarFloat>("cone_scale", 1.f);

    for (auto &prop : props.objects()) {
        if (Film *film = prop.try_get<Film>()) {
            if (m_film)
                Throw("Only one film can be specified per sensor.");
            m_film = film;
        } else if (Sampler *sampler = prop.try_get<Sampler>()) {
            if (m_sampler)
                Throw("Only one sampler can be specified per sensor.");
            m_sampler = sampler;
        }
    }

    auto pmgr = PluginManager::instance();
    if (!m_film) {
        // Instantiate an high dynamic range film if none was specified
        Properties props_film("hdrfilm");
        m_film = static_cast<Film *>(pmgr->create_object<Film>(props_film));
    }

    if (!m_sampler) {
        // Instantiate an independent filter with 4 samples/pixel if none was specified
        Properties props_sampler("independent");
        props_sampler.set("sample_count", 4);
        m_sampler = static_cast<Sampler *>(pmgr->create_object<Sampler>(props_sampler));
    }

    m_resolution = ScalarVector2f(m_film->crop_size());

    // Load SRF function if working in spectral mode
    m_srf = nullptr;
    if (props.has_property("srf")) {
        if constexpr (is_spectral_v<Spectrum>) {
            m_srf = props.get_surface_field<Field>("srf");
        } else {
            Throw("Sensor(): Spectral Response Function should be used in combination with a"
                  "spectral variant");
        }
    }

    if (const Field *film_srf = m_film->sensor_response_function()) {
        if (m_srf != nullptr) {
            Throw("Sensor(): Spectral response function defined previously in sensor, "
                  "but another was found in film.");
        } else {
            m_srf = film_srf;
        }
    }

    std::string_view rs_type = props.get<std::string_view>("rolling_shutter_type", "none");
    if (rs_type == "none")
        m_rolling_shutter_type = RollingShutterType::None;
    else if (rs_type == "top")
        m_rolling_shutter_type = RollingShutterType::Top;
    else if (rs_type == "bottom")
        m_rolling_shutter_type = RollingShutterType::Bottom;
    else if (rs_type == "left")
        m_rolling_shutter_type = RollingShutterType::Left;
    else if (rs_type == "right")
        m_rolling_shutter_type = RollingShutterType::Right;
    else
        Throw("Invalid rolling_shutter_type \"%s\", must be one of: 'none', "
              "'top', 'bottom', 'left', or 'right'!", rs_type);

    m_rolling_shutter_duration = props.get<ScalarFloat>("rolling_shutter_duration", 0.f);
    m_rolling_shutter_discrete = props.get<bool>("rolling_shutter_discrete", false);
    validate_shutter();

    // An optional inverse CDF at evenly spaced probabilities. Keeping the
    // table on the sensor avoids another sampler dimension and makes the
    // mapping available to custom sensors using the same time helper.
    if (props.has_property("shutter_table")) {
        auto tokens = string::tokenize(props.get<std::string_view>("shutter_table"));
        if (tokens.size() < 2)
            Throw("'shutter_table' requires at least two quantiles.");

        std::vector<ScalarFloat> table;
        table.reserve(tokens.size());
        for (const std::string &token : tokens) {
            ScalarFloat value;
            try {
                value = string::stof<ScalarFloat>(token);
            } catch (...) {
                Throw("Invalid 'shutter_table' quantile \"%s\".", token);
            }

            if (!std::isfinite(value) || value < 0.f || value > 1.f ||
                (!table.empty() && value < table.back()))
                Throw("'shutter_table' must contain nondecreasing finite "
                      "quantiles in [0, 1].");
            table.push_back(value);
        }
        m_shutter_table_size = (uint32_t) table.size();
        m_shutter_table = dr::load<DynamicBuffer<Float>>(table.data(), table.size());
    }
}

MI_VARIANT void Sensor<Float, Spectrum>::validate_shutter() const {
    if (!std::isfinite(m_shutter_open) || !std::isfinite(m_shutter_open_time) ||
        m_shutter_open_time < 0.f)
        Throw("Shutter opening time must be less than or equal to the shutter "
              "closing time and both must be finite!");
    if (!std::isfinite(m_rolling_shutter_duration) ||
        m_rolling_shutter_duration < 0.f || m_rolling_shutter_duration > 1.f)
        Throw("The 'rolling_shutter_duration' parameter must be in [0, 1]!");
}

MI_VARIANT std::pair<typename Sensor<Float, Spectrum>::Wavelength, Spectrum>
Sensor<Float, Spectrum>::sample_wavelengths(const SurfaceInteraction3f& /*si*/, Float sample,
                                            Mask active) const {
    if constexpr (is_spectral_v<Spectrum>) {
        if (m_srf != nullptr) {
            /* HSR (upstream PR #1710): a sensor-level SRF importance-samples the
               wavelength axis, so the Monte Carlo weight must be the INVERSE PDF --
               integral/eval at the sampled wavelength -- exactly as the default
               sample_wavelength() path returns 1/pdf. sample_spectrum()'s second
               return is eval/pdf, which for a distribution-backed spectrum collapses
               to the curve's INTEGRAL: a constant. That silently multiplies the
               measurement by the SRF a second time (hdrfilm applies the response at
               develop), and an SRF numerically equal to the default sampling PDF --
               which should reproduce the default arm exactly -- instead returned a
               flat weight (measured by test/regression/_mitsuba_srf_weight_contract
               before this fix; its verdict assert flips when this lands). */
            SurfaceInteraction3f si2 = dr::zeros<SurfaceInteraction3f>();
            auto [wavelengths, unused] = m_srf->sample_spectrum(
                    si2, math::sample_shifted<Wavelength>(sample), active);
            si2.wavelengths = wavelengths;
            Wavelength pdf = m_srf->pdf_spectrum(si2, active);
            Spectrum weight = dr::select(pdf > 0.f, dr::rcp(pdf), 0.f);
            return { wavelengths, weight };
        }
    } else {
        DRJIT_MARK_USED(active);
    }

    return sample_wavelength<Float, Spectrum>(sample);
}

MI_VARIANT Float Sensor<Float, Spectrum>::rolling_shutter_scan_pos(
    const Point2f &position_sample) const {
    size_t axis = (m_rolling_shutter_type == RollingShutterType::Top ||
                   m_rolling_shutter_type == RollingShutterType::Bottom) ? 1 : 0;
    bool reverse = m_rolling_shutter_type == RollingShutterType::Bottom ||
                   m_rolling_shutter_type == RollingShutterType::Right;
    ScalarFloat size = ScalarFloat(m_film->size()[axis]);
    Float pos = position_sample[axis] * ScalarFloat(m_film->crop_size()[axis]) +
                ScalarFloat(m_film->crop_offset()[axis]);

    // A reconstruction filter can sample outside the film. Extend the
    // exposure of the nearest edge there, keeping all times in range.
    if (m_rolling_shutter_discrete) {
        // Cycles uses a single time per scanline at its trailing edge.
        Float row = dr::clip(dr::floor(pos), 0.f, size - 1.f);
        return (reverse ? size - row : row + 1.f) / size;
    }
    Float scan_pos = dr::clip(pos / size, 0.f, 1.f);
    return reverse ? 1.f - scan_pos : scan_pos;
}

MI_VARIANT Float Sensor<Float, Spectrum>::sample_rolling_shutter_time_impl(
    const Float &time, const Point2f &position_sample) const {
    if (m_shutter_open_time == 0.f)
        return time;

    ScalarFloat duration = m_rolling_shutter_type == RollingShutterType::None
                               ? 1.f : m_rolling_shutter_duration;
    Float sample = time;
    if (m_shutter_table_size && duration != 0.f) {
        uint32_t last = m_shutter_table_size - 1;
        Float u = (time - m_shutter_open) / m_shutter_open_time;
        Float x = dr::clip(u, 0.f, 1.f) * ScalarFloat(last);
        UInt32 i = dr::minimum(UInt32(x), last - 1);
        Float t0 = dr::gather<Float>(m_shutter_table, i),
              t1 = dr::gather<Float>(m_shutter_table, i + 1);
        sample = dr::fmadd(dr::lerp(t0, t1, x - Float(i)),
                           m_shutter_open_time, m_shutter_open);
    }
    if (duration == 1.f)
        return sample;

    return dr::fmadd(rolling_shutter_scan_pos(position_sample),
                     (1.f - duration) * m_shutter_open_time,
                     dr::fmadd(sample, duration, m_shutter_open * (1.f - duration)));
}

MI_VARIANT Float Sensor<Float, Spectrum>::eval_rolling_shutter_weight_impl(
    const Float &time, const Point2f &position_sample) const {
    if (m_shutter_open_time == 0.f)
        return 1.f;

    ScalarFloat duration = m_rolling_shutter_type == RollingShutterType::None
                               ? 1.f : m_rolling_shutter_duration;
    if (duration == 0.f)
        return 0.f;
    if (duration == 1.f && !m_shutter_table_size)
        return 1.f;

    Float u = (time - m_shutter_open) / m_shutter_open_time;
    if (duration != 1.f)
        u = (u - rolling_shutter_scan_pos(position_sample) * (1.f - duration)) /
            duration;
    if (!m_shutter_table_size)
        return dr::select(u >= 0.f && u <= 1.f, Float(1.f / duration), Float(0.f));

    // Each piecewise-linear interval carries 1 / last of the probability
    // mass. A repeated quantile is a point mass, like a zero-duration row.
    uint32_t last = m_shutter_table_size - 1;
    auto lookup = [&](const UInt32 &i) { return dr::gather<Float>(m_shutter_table, i); };
    UInt32 i = dr::binary_search<UInt32>(
        1u, last, [&](const UInt32 &j) { return lookup(j) <= u; }) - 1;
    Float t0 = lookup(i), t1 = lookup(i + 1);
    Mask exposed = u >= t0 && u <= t1 && t1 > t0;
    Float width = dr::select(exposed, t1 - t0, 1.f);
    return dr::select(exposed, dr::rcp(width * (duration * ScalarFloat(last))), 0.f);
}

// =============================================================================
// ProjectiveCamera interface
// =============================================================================

MI_VARIANT ProjectiveCamera<Float, Spectrum>::ProjectiveCamera(const Properties &props)
    : Base(props) {
    // Distance to the near clipping plane
    m_near_clip = props.get<ScalarFloat>("near_clip", 1e-2f);
    // Distance to the far clipping plane
    m_far_clip = props.get<ScalarFloat>("far_clip", 1e4f);
    // Distance to the focal plane
    m_focus_distance = props.get<ScalarFloat>("focus_distance", (float) m_far_clip);
    // Ratio of physical pixel width to pixel height
    ScalarFloat pixel_aspect_ratio = props.get<ScalarFloat>("pixel_aspect_ratio", 1.f);
    if (!std::isfinite(pixel_aspect_ratio) || pixel_aspect_ratio <= 0.f)
        Throw("The 'pixel_aspect_ratio' parameter must be > 0!");
    m_pixel_aspect_ratio = pixel_aspect_ratio;

    if (m_near_clip <= 0.f)
        Throw("The 'near_clip' parameter must be greater than zero!");
    if (m_near_clip >= m_far_clip)
        Throw("The 'near_clip' parameter must be smaller than 'far_clip'.");

}

MI_VARIANT void ProjectiveCamera<Float, Spectrum>::parameters_changed(
    const std::vector<std::string> &keys) {
    if (keys.empty() || string::contains(keys, "pixel_aspect_ratio")) {
        if (dr::width(m_pixel_aspect_ratio) != 1)
            Throw("The 'pixel_aspect_ratio' parameter must have one value!");
        ScalarFloat ratio = dr::slice(m_pixel_aspect_ratio);
        if (!std::isfinite(ratio) || ratio <= 0.f)
            Throw("The 'pixel_aspect_ratio' parameter must be > 0!");
    }
    Base::parameters_changed(keys);
}

MI_VARIANT ProjectiveCamera<Float, Spectrum>::~ProjectiveCamera() { }

// =============================================================================
// Helper functions
// =============================================================================

double parse_fov(const Properties &props, double aspect) {
    if (props.has_property("fov") && props.has_property("focal_length"))
        Throw("Please specify either a focal length ('focal_length') or a "
                "field of view ('fov')!");

    double fov;
    std::string fov_axis;

    if (props.has_property("fov")) {
        fov = props.get<double>("fov");

        fov_axis = string::to_lower(props.get<std::string_view>("fov_axis", "x"));

        if (fov_axis == "smaller")
            fov_axis = aspect > 1 ? "y" : "x";
        else if (fov_axis == "larger")
            fov_axis = aspect > 1 ? "x" : "y";
    } else {
        std::string f = props.get<std::string>("focal_length", "50mm");
        if (string::ends_with(f, "mm"))
            f = f.substr(0, f.length() - 2);

        double value;
        try {
            value = string::stof<double>(f);
        } catch (...) {
            Throw("Could not parse the focal length (must be of the form "
                "<x>mm, where <x> is a positive integer)!");
        }

        fov = 2.0 *
                dr::rad_to_deg(dr::atan(dr::sqrt(double(36 * 36 + 24 * 24)) / (2.0 * value)));
        fov_axis = "diagonal";
    }

    double result;
    if (fov_axis == "x") {
        result = fov;
    } else if (fov_axis == "y") {
        result = dr::rad_to_deg(
            2.0 * dr::atan(dr::tan(0.5 * dr::deg_to_rad(fov)) * aspect));
    } else if (fov_axis == "diagonal") {
        double diagonal = 2.0 * dr::tan(0.5 * dr::deg_to_rad(fov));
        double width    = diagonal / dr::sqrt(1.0 + 1.0 / (aspect * aspect));
        result = dr::rad_to_deg(2.0 * dr::atan(width * 0.5));
    } else {
        Throw("The 'fov_axis' parameter must be set to one of 'smaller', "
                "'larger', 'diagonal', 'x', or 'y'!");
    }

    if (result <= 0.0 || result >= 180.0)
        Throw("The horizontal field of view must be in the range [0, 180]!");

    return result;
}

MI_INSTANTIATE_CLASS(Sensor)
MI_INSTANTIATE_CLASS(ProjectiveCamera)
NAMESPACE_END(mitsuba)
