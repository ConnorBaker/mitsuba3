#include <cmath>
#include <limits>
#include <mitsuba/core/properties.h>
#include <mitsuba/render/phase.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _phase-draine:

Draine phase function (:monosp:`draine`)
-------------------------------------------

.. pluginparameters::

 * - g
   - |float|
   - Signed shape parameter in the open interval (-1, 1). Default 0.
 * - alpha
   - |float|
   - Nonnegative coefficient of the squared scattering cosine. Default 0.

The normalized Draine (2003) model multiplies the Henyey-Greenstein lobe
by :math:`1+\\alpha\\cos^2\\theta`. Setting :math:`\\alpha=0` recovers HG.
With :math:`g=0` and :math:`\\alpha=1`, this yields the unpolarized
Rayleigh distribution. The scattering cosine is measured relative to the
incoming propagation direction. The two shape parameters are constant.
The polarized variant treats the scalar distribution as a depolarizer.

*/
template <typename Float, typename Spectrum>
class DrainePhaseFunction final : public PhaseFunction<Float, Spectrum> {
public:
    MI_IMPORT_BASE(PhaseFunction, m_flags, m_components)
    MI_IMPORT_TYPES(PhaseFunctionContext)

    DrainePhaseFunction(const Properties &props) : Base(props) {
        m_g = props.get<ScalarFloat>("g", 0.f);
        m_alpha = props.get<ScalarFloat>("alpha", 0.f);
        if (!(std::abs(m_g) < 1.f) || !std::isfinite(m_alpha) || m_alpha < 0.f)
            Throw("Draine requires -1 < g < 1 and finite alpha >= 0.");
        m_flags = +PhaseFunctionFlags::Anisotropic;
        m_components.push_back(m_flags);
    }

    // Invert the CDF in HG probability coordinates t rather than in
    // cos(theta). For g = |g|, h = 1-g, d = h+2gt, y = 1-g+g^2,
    // x = sin^2(theta/2) = h^2 (1-t) (1+gt) / d^2.
    // Integrating (1-2x)^2 from 0 to t gives
    // t [3h(h-yt)^2 + h y^2 t^2 + 6g(1+g^2)^2 t^3] / (3 d^3).
    // The resulting quartic has no divisions by g or alpha. Bisection
    // also handles the flat region near cos(theta)=0 for large alpha.
    MI_INLINE Float invert(const Float &u) const {
        if (m_alpha == 0.f)
            return u;
        double g = std::abs(double(m_g)), h = 1. - g, y = h + g * g,
               a = double(m_alpha) / 3., inv_z = 1. / (1. + a * (1. + 2. * g * g));
        auto c = [](double v) { return ScalarFloat(v); };
        ScalarFloat b0 = c(h * h * h), b1 = c(6. * g * h * h),
                    b2 = c(12. * g * g * h), b3 = c(8. * g * g * g);
        Float q0 = -b0 * u,
              q1 = c(h * h * h * (1. + 3. * a) * inv_z) - b1 * u,
              q2 = c(6. * h * h * (g - a * y) * inv_z) - b2 * u,
              q3 = c(4. * h * (3. * g * g + a * y * y) * inv_z) - b3 * u,
              q4 = c(2. * g * (4. * g * g + 3. * a * (1. + g * g) * (1. + g * g)) * inv_z);
        Float lo = 0.f, hi = 1.f;
        for (int i = 0; i < std::numeric_limits<ScalarFloat>::digits; ++i) {
            Float t = (lo + hi) * .5f;
            Float value = dr::fmadd(dr::fmadd(dr::fmadd(dr::fmadd(q4, t, q3), t, q2), t, q1), t, q0);
            lo = dr::select(value < 0.f, t, lo);
            hi = dr::select(value < 0.f, hi, t);
        }
        return dr::select(u == 0.f || u == 1.f, u, .5f * (lo + hi));
    }

    MI_INLINE Float density(const Float &x) const {
        ScalarFloat g = std::abs(m_g), h = 1.f - g;
        Float d = h * h + 4.f * g * x;
        ScalarFloat z = 1.f + m_alpha * ((1.f + 2.f * g * g) / 3.f);
        Float correction = dr::fmadd(m_alpha / z, dr::square(1.f - 2.f * x), 1.f / z);
        return (dr::InvFourPi<ScalarFloat> * h * (1.f + g)) *
               correction / (d * dr::sqrt(d));
    }

    std::tuple<Vector3f, Spectrum, Float>
    sample(const PhaseFunctionContext & /* ctx */, const MediumInteraction3f &mi,
           Float /* sample1 */, const Point2f &sample, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::PhaseFunctionSample, active);
        ScalarFloat g = std::abs(m_g), h = 1.f - g;
        Float t = invert(sample.x()), d = h + 2.f * g * t,
              x = dr::clip(dr::square(h / d) * (1.f - t) * (1.f + g * t), 0.f, 1.f);
        Float sin_theta = 2.f * dr::safe_sqrt(x * (1.f - x));
        auto [s, c] = dr::sincos(2.f * dr::Pi<ScalarFloat> * sample.y());
        Float z = 2.f * x - 1.f;
        Vector3f wo = mi.to_world(Vector3f(sin_theta * c, sin_theta * s, m_g < 0.f ? -z : z));
        return { wo, depolarizer<Spectrum>() & active, dr::select(active, density(x), 0.f) };
    }

    std::pair<Spectrum, Float>
    eval_pdf(const PhaseFunctionContext & /* ctx */, const MediumInteraction3f &mi,
             const Vector3f &wo, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::PhaseFunctionEvaluate, active);
        // The chord retains the small angle when the dot product rounds to one.
        Float x = .25f * dr::squared_norm(m_g < 0.f ? wo - mi.wi : wo + mi.wi);
        Float pdf = dr::select(active, density(dr::minimum(x, 1.f)), 0.f);
        return { depolarizer<Spectrum>(pdf), pdf };
    }

    std::string to_string() const override {
        return tfm::format("DrainePhaseFunction[g=%g, alpha=%g]", m_g, m_alpha);
    }

    MI_DECLARE_CLASS(DrainePhaseFunction)
private:
    ScalarFloat m_g, m_alpha;
};

MI_EXPORT_PLUGIN(DrainePhaseFunction)
NAMESPACE_END(mitsuba)
