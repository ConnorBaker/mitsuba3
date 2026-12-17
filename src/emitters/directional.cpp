#include <mitsuba/core/bsphere.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/string.h>
#include <mitsuba/core/warp.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/texture.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _emitter-directional:

Distant directional emitter (:monosp:`directional`)
---------------------------------------------------

.. pluginparameters::

 * - irradiance
   - |spectrum|
   - Spectral irradiance, which corresponds to the amount of spectral power
     per unit area received by a hypothetical surface normal to the specified
     direction.
   - |exposed|, |differentiable|

 * - to_world
   - |transform| or |animation|
   - Emitter-to-world transformation matrix (can be animated).
   - |exposed|

 * - direction
   - |vector|
   - Alternative (and exclusive) to `to_world`. Direction towards which the
     emitter is radiating in world coordinates.

 * - angle
   - |float|
   - Angular diameter of the emitter in degrees (Default: 0). A positive
     value spreads the light over a cone of this opening angle around the
     direction, which turns hard shadows into penumbrae. The sun subtends
     about 0.53 degrees.
   - |exposed|

This emitter plugin implements a distant directional source which radiates a
specified power per unit area along a fixed direction. By default, the emitter
radiates in the direction of the positive Z axis, i.e. :math:`(0, 0, 1)`.

When ``angle`` is positive, every light sample draws a direction uniformly
within the cone and receives the full irradiance, so the emitter averages the
irradiance over the disk. It remains a degenerate emitter that BSDF sampling
cannot hit, which matches how most production renderers treat a sun with an
angular diameter.

For one finite disk per scene, ``finite_disk_mis`` enables CUDA RGB or
single-wavelength native path mode. It uses a solid-angle density and evaluates
the disk separately from the World when a path escapes. Irradiance defines
incident power on a plane normal to the disk axis.

.. tabs::
    .. code-tab:: xml
        :name: directional-light

        <emitter type="directional">
            <vector name="direction" value="1.0, 0.0, 0.0"/>
            <rgb name="irradiance" value="1.0"/>
        </emitter>

    .. code-tab:: python

        'type': 'directional',
        'direction': [1.0, 0.0, 0.0],
        'irradiance': {
            'type': 'rgb',
            'value': 1.0,
        }

*/

MI_VARIANT class DirectionalEmitter final : public Emitter<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Emitter, m_flags, m_to_world, m_needs_sample_3,
                   world_transform, traverse_world_transform)
    MI_IMPORT_TYPES(Field, Scene, Texture)

    DirectionalEmitter(const Properties &props) : Base(props) {
        // Until `set_scene` is called, we have no information
        // about the scene and default to the unit bounding sphere.
        m_bsphere = ScalarBoundingSphere3f(ScalarPoint3f(0.f), 1.f);

        if (props.has_property("direction")) {
            if (props.has_property("to_world"))
                Throw("Only one of the parameters 'direction' and 'to_world' "
                      "can be specified at the same time!'");

            ScalarVector3f direction(dr::normalize(props.get<ScalarVector3f>("direction")));
            auto [up, unused] = coordinate_system(direction);

            m_to_world = ScalarAffineTransform4f::look_at(0.0f, ScalarPoint3f(direction), up);
            dr::make_opaque(m_to_world);
        }

        m_irradiance = props.get_emissive_surface_field<Field>("irradiance", 1.f);
        if constexpr (is_spectral_v<Spectrum>)
            require_field_spectral_evaluable(m_irradiance.get(), "irradiance");

        if (m_irradiance->is_spatially_varying())
            Throw("Expected a non-spatially varying irradiance spectra!");

        ScalarFloat angle = props.get<ScalarFloat>("angle", 0.f);
        if (angle < 0.f || angle >= 180.f)
            Throw("The angular diameter must lie in [0, 180) degrees, got %f!", angle);
        m_angle = angle;

        // The direction sample is only needed to sample the cone
        m_needs_sample_3 = angle > 0.f;

        m_disk_mis = props.get<bool>("finite_disk_mis", false) && angle > 0.f;
        if (m_disk_mis && !(dr::is_cuda_v<Float> && !is_polarized_v<Spectrum> &&
                            (is_rgb_v<Spectrum> || (is_spectral_v<Spectrum> && dr::size_v<Spectrum> == 1))))
            Throw("Finite directional disk MIS requires unpolarized CUDA RGB or single-wavelength CUDA.");
        m_flags = EmitterFlags::Infinite | (m_disk_mis ? EmitterFlags::FiniteDisk
                                                      : EmitterFlags::DeltaDirection);
        parameters_changed();
    }

    void traverse(TraversalCallback *cb) override {
        Base::traverse(cb);
        cb->put("irradiance",  m_irradiance,  ParamFlags::Differentiable);
        cb->put("angle",       m_angle,       ParamFlags::NonDifferentiable);
        traverse_world_transform(cb);
    }

    void parameters_changed(const std::vector<std::string> &keys = {}) override {
        if (keys.empty() || string::contains(keys, "angle")) {
            m_cos_cutoff = dr::cos(dr::deg_to_rad(m_angle) * 0.5f);
            dr::make_opaque(m_angle, m_cos_cutoff);
            if (m_disk_mis) {
                // q = 1 - cos(half-angle), formed without cancellation. The
                // cone solid angle is 2*pi*q and the projected disk area is pi*q*(2-q).
                m_one_minus_cos = 2.f * dr::square(dr::sin(dr::deg_to_rad(m_angle) * .25f));
                if (dr::any(m_one_minus_cos <= 0.f || m_angle >= 180.f))
                    Throw("Finite directional disk MIS requires a positive angular diameter below 180 degrees.");
                m_disk_pdf = dr::InvTwoPi<Float> * dr::rcp(m_one_minus_cos);
                m_disk_inv_area = dr::InvPi<Float> *
                    dr::rcp(m_one_minus_cos * (2.f - m_one_minus_cos));
                dr::make_opaque(m_one_minus_cos, m_disk_pdf, m_disk_inv_area);
            }
        }
        Base::parameters_changed(keys);
    }

    /// Direction of the light, or a uniformly sampled direction in the cone
    Vector3f sample_cone(const AffineTransform4f &to_world, const Point2f &sample) const {
        if (!m_disk_mis)
            return to_world * warp::square_to_uniform_cone(sample, m_cos_cutoff);

        Point2f p = warp::square_to_uniform_disk_concentric(sample);
        Float radial = m_one_minus_cos * dr::squared_norm(p);
        p *= dr::safe_sqrt(m_one_minus_cos * (2.f - radial));
        // The disk covers an angular region around the axis. Object scale
        // and shear do not change its solid-angle distribution.
        return Frame3f(disk_axis(to_world)).to_world(Vector3f(p.x(), p.y(), 1.f - radial));
    }

    Vector3f disk_axis(const AffineTransform4f &to_world) const {
        return dr::normalize(to_world * Vector3f(0.f, 0.f, 1.f));
    }

    Mask inside_disk(const Vector3f &outgoing, const Float &time) const {
        return dr::squared_norm(outgoing + disk_axis(world_transform(time))) <= 2.f * m_one_minus_cos;
    }

    void set_scene(const Scene *scene) override {
        if (scene->bbox().valid()) {
            m_bsphere = scene->bbox().bounding_sphere();
            m_bsphere.radius =
                dr::maximum(math::RayEpsilon<Float>,
                        m_bsphere.radius * (1.f + math::RayEpsilon<Float>) );
        } else {
            m_bsphere.center = 0.f;
            m_bsphere.radius = math::RayEpsilon<Float>;
        }
    }

    Spectrum eval(const SurfaceInteraction3f & /*si*/,
                  Mask /*active*/) const override {
        return 0.f;
    }

    std::pair<Ray3f, Spectrum> sample_ray(Float time, Float wavelength_sample,
                                          const Point2f &spatial_sample,
                                          const Point2f &direction_sample,
                                          Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::EndpointSampleRay, active);

        // 1. Sample directional component (fixed unless 'angle' is positive)
        Vector3f d_global = sample_cone(world_transform(time), direction_sample);

        // 2. Sample spatial component on a disk perpendicular to the ray
        //    that covers the scene bounding sphere
        Point2f offset = warp::square_to_uniform_disk_concentric(spatial_sample);
        Frame3f frame(d_global);
        Point3f origin = m_bsphere.center +
            (frame.s * offset.x() + frame.t * offset.y() - d_global) * m_bsphere.radius;

        // 3. Sample spectral component
        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        si.t    = 0.f;
        si.time = time;
        si.p    = origin;
        si.uv   = spatial_sample;
        auto [wavelengths, wav_weight] =
            sample_wavelengths(si, wavelength_sample, active);

        Spectrum weight =
            wav_weight * dr::Pi<Float> * dr::square(m_bsphere.radius);

        if (m_disk_mis)
            weight *= m_disk_inv_area / m_disk_pdf;
        return { Ray3f(origin, d_global, time, wavelengths),
                 depolarizer<Spectrum>(weight) };
    }

    std::pair<DirectionSample3f, Spectrum>
    sample_direction(const Interaction3f &it, const Point2f &sample,
                     Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::EndpointSampleDirection, active);

        Vector3f d = sample_cone(world_transform(it.time), sample);
        // Needed when the reference point is on the sensor, which is not part of the bbox
        Float radius = dr::maximum(m_bsphere.radius, dr::norm(it.p - m_bsphere.center));
        Float dist = 2.f * radius;

        DirectionSample3f ds;
        ds.p      = it.p - d * dist;
        ds.n      = d;
        ds.uv     = Point2f(0.f);
        ds.time   = it.time;
        ds.pdf    = m_disk_mis ? m_disk_pdf : Float(1.f);
        ds.delta  = !m_disk_mis;
        ds.emitter = this;
        ds.d      = -d;
        ds.dist   = dist;

        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        si.wavelengths          = it.wavelengths;

        UnpolarizedSpectrum spec = m_irradiance->eval(si, active);
        if (m_disk_mis)
            spec *= m_disk_inv_area / ds.pdf;
        return { ds, depolarizer<Spectrum>(spec) };
    }

    Spectrum eval_direction(const Interaction3f &it,
                            const DirectionSample3f &ds,
                            Mask active) const override {
        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        si.wavelengths = it.wavelengths;
        if (!m_disk_mis)
            return depolarizer<Spectrum>(m_irradiance->eval(si, active));

        active &= inside_disk(ds.d, ds.time);
        Spectrum value = depolarizer<Spectrum>(m_irradiance->eval(si, active));
        return dr::select(active, value * m_disk_inv_area, Spectrum(0.f));
    }

    Float pdf_direction(const Interaction3f & /*it*/,
                        const DirectionSample3f &ds,
                        Mask active) const override {
        if (!m_disk_mis)
            return 0.f;
        return dr::select(active && inside_disk(ds.d, ds.time), m_disk_pdf, Float(0.f));
    }

    std::pair<Wavelength, Spectrum>
    sample_wavelengths(const SurfaceInteraction3f &si, Float sample,
                       Mask active) const override {
        return m_irradiance->sample_spectrum(
            si, math::sample_shifted<Wavelength>(sample), active);
    }

    std::pair<PositionSample3f, Float>
    sample_position(Float /*time*/, const Point2f & /*sample*/,
                    Mask /*active*/) const override {
        if constexpr (dr::is_jit_v<Float>) {
            // When vcalls are recorded in symbolic mode, we can't throw an exception,
            // even though this result will be unused.
            return { dr::zeros<PositionSample3f>(),
                     dr::full<Float>(dr::NaN<ScalarFloat>) };
        } else {
            NotImplementedError("sample_position");
        }
    }

    ScalarBoundingBox3f bbox() const override {
        // This emitter does not occupy any particular region
        // of space, return an invalid bounding box
        return ScalarBoundingBox3f();
    }

    std::string to_string() const override {
        std::ostringstream oss;
        oss << "DirectionalEmitter[" << std::endl
            << "  irradiance = " << string::indent(m_irradiance) << ","
            << std::endl
            << "  angle = " << m_angle << "," << std::endl
            << "  bsphere = " << string::indent(m_bsphere) << "," << std::endl
            << "]";
        return oss.str();
    }

    MI_DECLARE_CLASS(DirectionalEmitter)

protected:
    ref<Field> m_irradiance;
    Float m_angle, m_cos_cutoff;
    Float m_one_minus_cos = 0.f, m_disk_pdf = 0.f, m_disk_inv_area = 0.f;
    bool m_disk_mis = false;
    ScalarBoundingSphere3f m_bsphere;

    MI_TRAVERSE_CB(Base, m_irradiance, m_angle, m_cos_cutoff,
                   m_one_minus_cos, m_disk_pdf, m_disk_inv_area)
};

MI_EXPORT_PLUGIN(DirectionalEmitter)
NAMESPACE_END(mitsuba)
