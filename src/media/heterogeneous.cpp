#include <mitsuba/core/frame.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/warp.h>
#include <mitsuba/render/interaction.h>
#include <mitsuba/render/medium.h>
#include <mitsuba/render/phase.h>
#include <mitsuba/render/sampler.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/volume.h>

NAMESPACE_BEGIN(mitsuba)


/**!

.. _medium-heterogeneous:

Heterogeneous medium (:monosp:`heterogeneous`)
-----------------------------------------------

.. pluginparameters::

 * - emission
   - |float|, |spectrum| or |volume|
   - Optional radiance source per unit distance in the extinction domain.
     The `volpath` and `volpathmis` integrators evaluate it at potential
     collisions including null events. This requires no emitter list entry.

 * - emission_scale
   - |float|
   - Nonnegative multiplier of the emission coefficient (Default 1).
     Extinction `scale` does not multiply the emission coefficient.

 * - emission_sampling_rate
   - |float|
   - Optional lower bound on the scalar tracking rate in emitting media,
     measured in inverse scene units. A positive value is required with
     zero extinction. Increasing this lowers variance at extra cost.

 * - albedo
   - |float|, |spectrum| or |volume|
   - Single-scattering albedo of the medium (Default: 0.75).
   - |exposed|, |differentiable|

 * - sigma_t
   - |float|, |spectrum| or |volume|
   - Extinction coefficient in inverse scene units (Default: 1).
   - |exposed|, |differentiable|

 * - sigma_a, sigma_s
   - |volume|, |volume|
   - Optional pair of nonnegative RGB absorption and scattering fields
     sharing one bounding box. Supply both in place of ``sigma_t`` and
     ``albedo``. The fields are filtered independently before computing
     extinction, with ``scale`` applied to both. Their maxima must bound
     each field over the entire volume.
   - |exposed|, |differentiable|

 * - scale
   - |float|
   - Optional scale factor that will be applied to the extinction parameter.
     It is provided for convenience when accommodating data based on different
     units, or to simply tweak the density of the medium. (Default: 1)
   - |exposed|

 * - majorant_factor
   - |float|
   - Safety factor on the majorant used by delta tracking. A value above 1
     keeps the majorant strictly above the densest voxel. (Default: 1)

 * - sample_emitters
   - |bool|
   - Flag to specify whether shadow rays should be cast from inside the volume (Default: |true|)
     If the medium is enclosed in a :ref:`dielectric <bsdf-dielectric>` boundary,
     shadow rays are ineffective and turning them off will significantly reduce
     render time. This can reduce render time up to 50% when rendering objects
     with subsurface scattering.

 * - (Nested plugin)
   - |phase|
   - A nested phase function that describes the directional scattering properties of
     the medium. When none is specified, the renderer will automatically use an instance of
     isotropic.
   - |exposed|, |differentiable|


This plugin provides a flexible heterogeneous medium implementation, which acquires its data
from nested volume instances. These can be constant, use a procedural function, or fetch data from
disk, e.g. using a 3D grid.

The medium is parametrized by the single scattering albedo and the extinction coefficient
:math:`\sigma_t`. The extinction coefficient should be provided in inverse scene units.
For instance, when a world-space distance of 1 unit corresponds to a meter, the
extinction coefficient should have units of inverse meters. For convenience,
the scale parameter can be used to correct the units. For instance, when the scene is in
meters and the coefficients are in inverse millimeters, set scale to 1000.

Both the albedo and the extinction coefficient can either be constant or textured,
and both parameters are allowed to be spectrally varying.

.. tabs::
    .. code-tab:: xml
        :name: lst-heterogeneous

        <!-- Declare a heterogeneous participating medium named 'smoke' -->
        <medium type="heterogeneous" id="smoke">
            <!-- Acquire extinction values from an external data file -->
            <volume name="sigma_t" type="gridvolume">
                <string name="filename" value="frame_0150.vol"/>
            </volume>

            <!-- The albedo is constant and set to 0.9 -->
            <float name="albedo" value="0.9"/>

            <!-- Use an isotropic phase function -->
            <phase type="isotropic"/>

            <!-- Scale the density values as desired -->
            <float name="scale" value="200"/>
        </medium>

        <!-- Attach the index-matched medium to a shape in the scene -->
        <shape type="obj">
            <!-- Load an OBJ file, which contains a mesh version
                 of the axis-aligned box of the volume data file -->
            <string name="filename" value="bounds.obj"/>

            <!-- Reference the medium by ID -->
            <ref name="interior" id="smoke"/>
            <!-- If desired, this shape could also declare
                a BSDF to create an index-mismatched
                transition, e.g.
                <bsdf type="dielectric"/>
            -->
        </shape>

    .. code-tab:: python

        # Declare a heterogeneous participating medium named 'smoke'
        'smoke': {
            'type': 'heterogeneous',

            # Acquire extinction values from an external data file
            'sigma_t': {
                'type': 'gridvolume',
                'filename': 'frame_0150.vol'
            },

            # The albedo is constant and set to 0.9
            'albedo': 0.9,

            # Use an isotropic phase function
            'phase': {
                'type': 'isotropic'
            },

            # Scale the density values as desired
            'scale': 200
        },

        # Attach the index-matched medium to a shape in the scene
        'shape': {
            'type': 'obj',
            # Load an OBJ file, which contains a mesh version
            # of the axis-aligned box of the volume data file
            'filename': 'bounds.obj',

            # Reference the medium by ID
            'interior': 'smoke',
            # If desired, this shape could also declare
            # a BSDF to create an index-mismatched
            # transition, e.g.
            # 'bsdf': {
            #     'type': 'isotropic'
            # },
        }
*/
template <typename Float, typename Spectrum>
class HeterogeneousMedium final : public Medium<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Medium, m_is_homogeneous, m_has_spectral_extinction,
                    m_phase_function)
    MI_IMPORT_TYPES(Field, Scene, Sampler, Texture, Volume)

    HeterogeneousMedium(const Properties &props) : Base(props) {
        m_is_homogeneous = false;
        Base::configure_emission(props);
        bool has_a = props.has_property("sigma_a"), has_s = props.has_property("sigma_s");
        if (has_a || has_s) {
            if (!(has_a && has_s) || props.has_property("albedo") ||
                props.has_property("sigma_t"))
                Throw("Supply both sigma_a and sigma_s without sigma_t or albedo.");
            if constexpr (!is_rgb_v<Spectrum>)
                Throw("The sigma_a and sigma_s pair requires RGB transport.");
            if (has_flag(m_phase_function->flags(), PhaseFunctionFlags::Microflake))
                Throw("Independent coefficient fields require a phase without projected area.");
            m_sigma_a = props.get_volume_field<Field>("sigma_a");
            m_sigma_s = props.get_volume_field<Field>("sigma_s");
        } else {
            m_albedo = props.get_volume_field<Field>("albedo", 0.75f);
            m_sigmat = props.get_volume_field<Field>("sigma_t", 1.0f);
            if constexpr (is_spectral_v<Spectrum>) {
                require_field_spectral_evaluable(m_albedo.get(), "albedo");
                require_field_spectral_evaluable(m_sigmat.get(), "sigma_t");
            }
        }

        m_scale = props.get<ScalarFloat>("scale", 1.0f);
        m_has_spectral_extinction = props.get<bool>("has_spectral_extinction", true);
        if (m_sigma_a && !m_has_spectral_extinction)
            Throw("Independent RGB coefficients require has_spectral_extinction=true.");
        m_majorant_factor = props.get<ScalarFloat>("majorant_factor", 1.f);
        if (!std::isfinite(m_majorant_factor) || m_majorant_factor < 1.f)
            Throw("majorant_factor must be finite and at least one.");

        if (Base::has_emission()) {
            m_min_rate = props.get<ScalarFloat>("emission_sampling_rate", 0.f);
            if (!std::isfinite(m_min_rate) || m_min_rate < 0.f)
                Throw("emission_sampling_rate must be finite and nonnegative.");
        }
        update_majorant();
    }

    void traverse(TraversalCallback *cb) override {
        cb->put("scale",   m_scale,  ParamFlags::NonDifferentiable);
        if (m_sigma_a) {
            cb->put("sigma_a", m_sigma_a, ParamFlags::Differentiable);
            cb->put("sigma_s", m_sigma_s, ParamFlags::Differentiable);
        } else {
            cb->put("albedo",  m_albedo, ParamFlags::Differentiable);
            cb->put("sigma_t", m_sigmat, ParamFlags::Differentiable);
        }
        Base::traverse(cb);
    }

    void parameters_changed(const std::vector<std::string> &/*keys*/ = {}) override {
        update_majorant();
    }

    UnpolarizedSpectrum
    get_majorant(const MediumInteraction3f & /* mi */,
                 Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::MediumEvaluate, active);
        return m_max_density;
    }

    std::tuple<UnpolarizedSpectrum, UnpolarizedSpectrum, UnpolarizedSpectrum>
    get_scattering_coefficients(const MediumInteraction3f &mi,
                                Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::MediumEvaluate, active);

        if (m_sigma_a) {
            // Interpolating an albedo texture would average ratios, losing
            // scattering energy when absorption and scattering vary independently.
            auto s = m_sigma_s->eval(mi, active);
            auto t = m_scale * (m_sigma_a->eval(mi, active) + s);
            return { m_scale * s, m_max_density - t, t };
        }
        auto sigmat = m_scale * m_sigmat->eval(mi, active);
        if (has_flag(m_phase_function->flags(), PhaseFunctionFlags::Microflake))
            sigmat *= m_phase_function->projected_area(mi, active);

        auto sigmas = sigmat * m_albedo->eval(mi, active);
        auto sigman = m_max_density - sigmat;
        return { sigmas, sigman, sigmat };
    }

    std::tuple<Mask, Float, Float>
    intersect_aabb(const Ray3f &ray) const override {
        return (m_sigma_a ? m_sigma_a : m_sigmat)->bbox().ray_intersect(ray);
    }

    std::string to_string() const override {
        std::ostringstream oss;
        oss << "HeterogeneousMedium[" << std::endl;
        if (m_sigma_a)
            oss << "  sigma_a = " << string::indent(m_sigma_a) << std::endl
                << "  sigma_s = " << string::indent(m_sigma_s) << std::endl;
        else
            oss << "  albedo  = " << string::indent(m_albedo) << std::endl
                << "  sigma_t = " << string::indent(m_sigmat) << std::endl;
        oss << "  scale   = " << string::indent(m_scale) << std::endl
            << "  majorant_factor = " << m_majorant_factor << std::endl
            << "]";
        return oss.str();
    }

    MI_DECLARE_CLASS(HeterogeneousMedium)
private:
    void update_majorant() {
        ScalarFloat rate;
        if (m_sigma_a) {
            if (m_sigma_a->bbox() != m_sigma_s->bbox())
                Throw("sigma_a and sigma_s require the same bounding box.");
            // A common scalar tracking law remains valid even if the
            // coefficient maxima occur in different voxels or channels.
            ScalarFloat a = m_sigma_a->max(), s = m_sigma_s->max();
            rate = m_scale * m_majorant_factor * (a + s);
            if (!(a >= 0.f && s >= 0.f && m_scale >= 0.f && std::isfinite(rate)))
                Throw("Coefficient bounds and scale must be finite and nonnegative.");
        } else {
            rate = m_scale * m_majorant_factor * m_sigmat->max();
        }
        if (Base::has_emission()) {
            rate = std::max(rate, m_min_rate);
            if (!(rate > 0.f && std::isfinite(rate)))
                Throw("Emissive grid requires positive extinction or emission_sampling_rate.");
        }
        m_max_density = dr::opaque<Float>(rate);
    }

    ref<Field> m_sigmat, m_albedo, m_sigma_a, m_sigma_s;
    ScalarFloat m_min_rate = 0.f;
    ScalarFloat m_scale, m_majorant_factor;
    Float m_max_density;

    MI_TRAVERSE_CB(Base, m_sigmat, m_albedo, m_sigma_a, m_sigma_s, m_max_density)
};

MI_EXPORT_PLUGIN(HeterogeneousMedium)
NAMESPACE_END(mitsuba)
