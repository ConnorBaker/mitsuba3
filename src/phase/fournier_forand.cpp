#include <array>
#include <cmath>
#include <mitsuba/core/distr_1d.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/render/phase.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _phase-fournier_forand:

Fournier-Forand phase function (:monosp:`fournier_forand`)
-----------------------------------------------------------

.. pluginparameters::

 * - ior
   - |float|
   - Relative particle index of refraction in [1.001, 2]. Default 1.33.
 * - backscatter
   - |float|
   - Fraction of scattered energy in the backward hemisphere in (0, 0.5). Default 0.1.

This model of scattering by particles in water follows Fournier and Forand
(doi:10.1117/12.190063) with the revised backscatter parameterization
of Fournier and Jonasz (doi:10.1117/12.366488). The
phase is evaluated analytically, with the energy of the unresolved forward
cone (half-angle about 0.48 microradians) spread uniformly inside the cone.
The sampling density uses the integrated mass in logarithmic angle bins.
Use the returned weight when sampling. Parameters are constant and the
polarized variant treats the scalar phase as a depolarizer.

*/
template <typename Float, typename Spectrum>
class FournierForandPhaseFunction final : public PhaseFunction<Float, Spectrum> {
public:
    MI_IMPORT_BASE(PhaseFunction, m_flags, m_components)
    MI_IMPORT_TYPES(PhaseFunctionContext)

    FournierForandPhaseFunction(const Properties &props) : Base(props) {
        m_ior = props.get<ScalarFloat>("ior", 1.33f);
        m_backscatter = props.get<ScalarFloat>("backscatter", .1f);
        if (!(m_ior >= 1.001f && m_ior <= 2.f && m_backscatter > 0.f && m_backscatter < .5f))
            Throw("Fournier-Forand requires 1.001 <= ior <= 2 and 0 < backscatter < 0.5.");
        m_flags = +PhaseFunctionFlags::Anisotropic;
        m_components.push_back(m_flags);

        // x = sin^2(theta/2), u = k x, a = -nu. The enclosed energy
        // F(x) = 1 - (1-x) H(u) + H(k) (1-2x) x (1-x) / 2
        // uses the divided difference H(u) = (u^a - 1) / (u - 1).
        // Thus F(1/2) = 1 - backscatter, including at k = 2.
        double n = double(m_ior) - 1., k = 4. / (3. * n * n), t = k / 2. - 1.,
               b = double(m_backscatter),
               a = t == 0. ? 2. * b : std::log1p(2. * b * t) / std::log1p(t);
        auto h = [a](double u) {
            return u == 1. ? a : std::expm1(a * std::log(u)) / (u - 1.);
        };
        double p = h(k);
        m_k = ScalarFloat(k);
        m_a = ScalarFloat(a);
        m_p = ScalarFloat(p);

        // Accumulate from the backward pole to avoid subtracting two
        // nearly equal CDF values in single precision for narrow lobes.
        std::array<ScalarFloat, Bins + 1> mass;
        double last = 1.;
        for (uint32_t i = 0; i < Bins; ++i) {
            double x = std::exp2(-double(i + 1) / Resolution);
            double value = 1. - (1. - x) * h(k * x) +
                           .5 * p * (1. - 2. * x) * x * (1. - x);
            mass[i] = ScalarFloat(last - value);
            last = value;
        }
        mass[Bins] = ScalarFloat(last);
        m_cap = mass[Bins] / Cutoff;
        m_distr = DiscreteDistribution<Float>(mass.data(), mass.size());
    }

    // Evaluate F'(x). At u = 1, expand H and H' together to avoid the
    // removable singularity and cancellation in the derivative.
    MI_INLINE Float density(Float x) const {
        Float u = m_k * dr::maximum(x, Cutoff), t = u - 1.f;
        Mask close = dr::abs(t) < .125f;
        Float inv = dr::rcp(dr::select(close, 1.f, t)), l = dr::log(u);
        Float h = dr::expm1(m_a * l) * inv;
        Float dh;
        if (m_a > .5f) {
            Float z = dr::expm1((m_a - 1.f) * l);
            dh = ((m_a - 1.f) * (z + 1.f) - z * inv) * inv;
        } else {
            dh = (m_a * dr::exp((m_a - 1.f) * l) - h) * inv;
        }

        ScalarFloat coeff[8];
        coeff[0] = m_a;
        for (int j = 1; j < 8; ++j)
            coeff[j] = coeff[j - 1] * (m_a - ScalarFloat(j)) / ScalarFloat(j + 1);
        Float local_h = coeff[7], local_dh = 0.f;
        for (int j = 6; j >= 0; --j) {
            local_dh = dr::fmadd(local_dh, t, local_h);
            local_h = dr::fmadd(local_h, t, coeff[j]);
        }
        h = dr::select(close, local_h, h);
        dh = dr::select(close, local_dh, dh);
        Float value = h - (m_k * (1.f - x)) * dh +
                      (.25f * m_p) * (3.f * dr::square(1.f - 2.f * x) - 1.f);
        return dr::select(x < Cutoff, m_cap, value) * dr::InvFourPi<ScalarFloat>;
    }

    MI_INLINE Float proposal(Float x, Mask active) const {
        Float y = dr::maximum(x, Cutoff);
        UInt32 bin = dr::minimum(UInt32(dr::maximum(0.f, -dr::log2(y)) * Resolution), Bins - 1);
        bin = dr::select(x < Cutoff, Bins, bin);
        Float jac = dr::select(x < Cutoff, 1.f / Cutoff,
                               (Resolution * dr::InvLogTwo<ScalarFloat>) / y);
        return m_distr.eval_pmf_normalized(bin, active) * jac * dr::InvFourPi<ScalarFloat>;
    }

    std::tuple<Vector3f, Spectrum, Float>
    sample(const PhaseFunctionContext & /* ctx */, const MediumInteraction3f &mi,
           Float sample1, const Point2f &sample2, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::PhaseFunctionSample, active);
        UInt32 i = m_distr.sample(sample1, active);
        Float x = dr::select(i == Bins, Cutoff * sample2.x(),
                             dr::exp2(-(Float(i) + sample2.x()) / Resolution));
        Float r = 2.f * dr::safe_sqrt(x * (1.f - x));
        auto [s, c] = dr::sincos(2.f * dr::Pi<ScalarFloat> * sample2.y());
        Vector3f wo = mi.to_world(Vector3f(r * c, r * s, 2.f * x - 1.f));
        Float pdf = proposal(x, active);
        Float weight = dr::select(active && pdf > 0.f, density(x) / pdf, 0.f);
        return { wo, depolarizer<Spectrum>(weight), pdf };
    }

    std::pair<Spectrum, Float>
    eval_pdf(const PhaseFunctionContext & /* ctx */, const MediumInteraction3f &mi,
             const Vector3f &wo, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::PhaseFunctionEvaluate, active);
        Float x = dr::minimum(.25f * dr::squared_norm(wo + mi.wi), 1.f);
        return { depolarizer<Spectrum>(density(x)) & active, proposal(x, active) };
    }

    std::string to_string() const override {
        return tfm::format("FournierForandPhaseFunction[ior=%g, backscatter=%g]",
                           m_ior, m_backscatter);
    }

    MI_DECLARE_CLASS(FournierForandPhaseFunction)
private:
    static constexpr uint32_t Resolution = 8, Bins = 44 * Resolution;
    static constexpr ScalarFloat Cutoff = 0x1p-44f;
    ScalarFloat m_ior, m_backscatter, m_a, m_k, m_p, m_cap;
    DiscreteDistribution<Float> m_distr;
    MI_TRAVERSE_CB(Base, m_distr)
};

MI_EXPORT_PLUGIN(FournierForandPhaseFunction)
NAMESPACE_END(mitsuba)
