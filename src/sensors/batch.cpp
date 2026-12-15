#include <mitsuba/core/fwd.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/fwd.h>
#include <mitsuba/render/sensor.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _sensor-batch:

Batch sensor (:monosp:`batch`)
--------------------------------------------

.. pluginparameters::

 * - srf
   - |spectrum|
   - Sensor Response Function that defines the :ref:`spectral sensitivity <explanation_srf_sensor>`
     of the sensor (Default: :monosp:`none`)

This meta-sensor groups multiple sub-sensors so that they can be rendered
simultaneously. This reduces tracing overheads in applications that need to
render many viewpoints, particularly in the context of differentiable
rendering.

This plugin can currently only be used in path tracing-style integrators, and
it is incompatible with the particle tracer. The horizontal resolution of the
film associated with this sensor must be a multiple of the number of
sub-sensors. In addition, all of the sub-sensors' films, samplers and shutter
timings are typically ignored and superseded by the film, sampler and shutter
timings specified for the `batch` sensor itself.

For rolling shutters or nonuniform exposures, set the readout and exposure
profile on each child camera and give it the same shutter interval as the
batch. The batch samples a uniform time in that interval. Each child maps it
to its own exposure using the position within its view.

.. tabs::
    .. code-tab:: xml
        :name: batch-sensor

        <sensor type="batch">
            <!-- Two perpendicular viewing directions -->
            <sensor name="sensor_1" type="perspective">
                <float name="fov" value="45"/>
                <transform name="to_world">
                    <lookat origin="0, 0, 1" target="0, 0, 0" up="0, 1, 0"/>
                </transform>
            </sensor>
            <sensor name="sensor_2" type="perspective">
                <float name="fov" value="45"/>
                <transform name="to_world">
                    <look_at origin="1, 0, 0" target="1, 2, 1" up="0, 1, 0"/>
                </transform>
            </sensor>
            <!-- film -->
            <!-- sampler -->
        </sensor>

    .. code-tab:: python

        'type': 'batch',
        # Two perpendicular viewing directions
        'sensor1': {
            'type': 'perspective',
            'fov': 45,
            'to_world': mi.ScalarAffineTransform4f().look_at(
                origin=[0, 0, 1],
                target=[0, 0, 0],
                up=[0, 1, 0]
            )
        },
        'sensor2': {
            'type': 'perspective',
            'fov': 45,
            'to_world': mi.ScalarAffineTransform4f().look_at(
                origin=[1, 0, 0],
                target=[0, 0, 0],
                up=[0, 1, 0]
            ),
        }
        'film_id': {
            'type': '<film_type>',
            # ...
        },
        'sampler_id': {
            'type': '<sampler_type>',
            # ...
        }
*/

MI_VARIANT class BatchSensor final : public Sensor<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sensor, m_film, m_shape, m_needs_sample_3, sample_wavelengths)
    MI_IMPORT_TYPES(Shape, SensorPtr)

    BatchSensor(const Properties &props) : Base(props) {
        if (this->has_shutter_profile())
            Throw("BatchSensor: set rolling shutter or shutter_table on the "
                  "child cameras, using the batch shutter interval.");

        for (auto &prop : props.objects()) {
            if (Base *sensor = prop.try_get<Base>()) {
                m_sensors.push_back(sensor);
            } else if (Shape *shape = prop.try_get<Shape>()) {
                if (shape->is_sensor()) {
                    // Inner sensors only have a weak ref to any parent shape
                    // to make sure lifetime of shapes are at least that of
                    // batch sensor
                    m_shapes.push_back(shape);
                    m_sensors.push_back(shape->sensor());
                } else {
                    Throw("BatchSensor: shapes can only be specified as "
                          "children if a sensor is associated with them!");
                }
            }
        }

        if (m_sensors.empty())
            Throw("BatchSensor: at least one child sensor must be specified!");

        ScalarPoint2u size = m_film->size();
        uint32_t sub_size = size.x() / (uint32_t) m_sensors.size();
        if (sub_size * (uint32_t) m_sensors.size() != size.x())
            Throw("BatchSensor: the horizontal resolution (currently %u) must "
                  "be divisible by the number of child sensors (%zu)!",
                  size.x(), m_sensors.size());

        validate_shutter_intervals();
        m_needs_sample_3 = false;
        for (size_t i = 0; i < m_sensors.size(); ++i) {
            m_sensors[i]->film()->set_size(ScalarPoint2u(sub_size, size.y()));
            m_sensors[i]->parameters_changed();
            m_needs_sample_3 |= m_sensors[i]->needs_aperture_sample();
        }

        m_sensors_dr = dr::load<DynamicBuffer<SensorPtr>>(m_sensors.data(),
                                                          m_sensors.size());
    }

    virtual std::pair<Ray3f, Spectrum>
    sample_ray(Float time, Float wavelength_sample,
               const Point2f &position_sample, const Point2f &aperture_sample,
               Mask active = true) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::EndpointSampleRay, active);

        Float  idx_f = position_sample.x() * (ScalarFloat) m_sensors.size();
        UInt32 idx_u = UInt32(idx_f);

        UInt32 index = dr::minimum(idx_u, (uint32_t) (m_sensors.size() - 1));
        Point2f position_sample_2(idx_f - Float(idx_u), position_sample.y());

        if (m_film->rfilter()->is_box_filter()) {
            // The integrator supplies crop-relative positions. Recover their
            // generating pixels before remapping them to the full child film.
            Vector2u crop_size;
            Point2u crop_offset;
            if constexpr (dr::is_jit_v<Float>) {
                auto lp = m_film->launch_params();
                crop_size = lp.crop_size;
                crop_offset = lp.crop_offset;
            } else {
                crop_size = Vector2u(m_film->crop_size());
                crop_offset = Point2u(m_film->crop_offset());
            }
            ScalarVector2u full_size(m_film->size()),
                           child_size(full_size.x() / (uint32_t) m_sensors.size(),
                                      full_size.y());
            Vector2f crop_extent(crop_size),
                     sampled = position_sample * crop_extent;
            Mask valid = dr::all((sampled >= 0.f) & (sampled < crop_extent));
            Vector2u local(dr::select(valid, sampled, Vector2f(0.f))),
                     pixel = local + Vector2u(crop_offset);
            UInt32 view = pixel.x() / child_size.x();
            Vector2f child_pixel(pixel.x() - view * child_size.x(), pixel.y());
            Vector2f child_extent(child_size);
            ScalarVector2f child_scale = dr::rcp(ScalarVector2f(child_size));
            Vector2f remapped = (child_pixel + (sampled - Vector2f(local))) * child_scale;

            // Preserve the uncropped ray when its normalization still names
            // the correct child pixel, including for ordinary RGB renders.
            auto uncropped = (crop_size == Vector2u(full_size)) &
                             (crop_offset == Point2u(0u));
            Vector2f candidate = dr::select(
                uncropped & dr::mask_t<Vector2f>(index == view, true),
                Vector2f(position_sample_2), remapped);
            // The child's multiply-back can itself cross a pixel boundary.
            candidate = detail::preserve_box_pixel(
                candidate, child_pixel, child_extent, Vector2f(child_scale));
            position_sample_2 = dr::select(valid, Point2f(candidate), position_sample_2);
            index = dr::select(valid, view, index);
        }

        SensorPtr sensor = dr::gather<SensorPtr>(m_sensors_dr, index, active);

        auto [ray, spec] =
            sensor->sample_ray(time, wavelength_sample, position_sample_2,
                               aperture_sample, active);

        // The `m_last_index` variable **needs** to be updated after the
        // virtual function call above. In recorded JIT modes, the tracing will
        // also cover this function and hence overwrite `m_last_index` as part
        // of that process. To "undo" that undesired side_effect, we must
        // update `m_last_index` after that virtual function call.
        m_last_index = index;

        return { ray, spec };
    }

    std::pair<DirectionSample3f, Spectrum>
    sample_direction(const Interaction3f &it, const Point2f &sample, Mask active) const override {
        DirectionSample3f result_1 = dr::zeros<DirectionSample3f>();
        Spectrum result_2 = dr::zeros<Spectrum>();

        // The behavior of random sampling a sensor instead of
        // querying `m_last_index` is useful for ptracer rendering. But it
        // is not desired if we call `sensor.sample_direction()` to
        // re-attach gradients. We detect the latter case by checking if
        // `it` has gradient tracking enabled.

        if (dr::grad_enabled(it)) {
            for (size_t i = 0; i < m_sensors.size(); ++i) {
                Mask active_i = active && (m_last_index == i);
                auto [rv_1, rv_2] =
                    m_sensors[i]->sample_direction(it, sample, active_i);
                rv_1.uv.x() += i * m_sensors[i]->film()->size().x();
                result_1[active_i] = rv_1;
                result_2[active_i] = rv_2;
            }
        } else {
            // Randomly sample a valid connection to a sensor
            Point2f sample_(sample);
            UInt32 valid_count(0u);

            for (size_t i = 0; i < m_sensors.size(); ++i) {
                auto [rv_1, rv_2] =
                    m_sensors[i]->sample_direction(it, sample_, active);
                rv_1.uv.x() += i * m_sensors[i]->film()->size().x();

                Mask active_i = active && (rv_1.pdf != 0.f);
                valid_count += dr::select(active_i, 1u, 0u);

                // Should we put this sample into the reservoir?
                Float  idx_f = sample_.x() * valid_count;
                UInt32 idx_u = UInt32(idx_f);
                Mask   accept = active_i && (idx_u == valid_count - 1u);

                // Reuse sample_.x
                sample_.x() = dr::select(active_i, idx_f - idx_u, sample_.x());

                // Update the result
                result_1[accept] = rv_1;
                result_2[accept] = rv_2;
            }

            // Account for reservoir sampling probability
            Float reservoir_pdf = dr::select(valid_count > 0u, valid_count, 1u) / (ScalarFloat) m_sensors.size();
            result_1.pdf /= reservoir_pdf;
            result_2 *= reservoir_pdf;
        }


        return { result_1, result_2 };
    }

    Float pdf_direction(const Interaction3f &it, const DirectionSample3f &ds,
                        Mask active) const override {
        Float result = dr::zeros<Float>();
        for (size_t i = 0; i < m_sensors.size(); ++i) {
            Mask active_i = active && (m_last_index == i);
            dr::masked(result, active_i) = m_sensors[i]->pdf_direction(it, ds, active_i);
        }
        return result;
    }

    Spectrum eval(const SurfaceInteraction3f &si, Mask active) const override {
        Spectrum result = dr::zeros<Spectrum>();
        for (size_t i = 0; i < m_sensors.size(); ++i) {
            Mask active_i = active && (m_last_index == i);
            result[active_i] = m_sensors[i]->eval(si, active_i);
        }
        return result;
    }

    ScalarBoundingBox3f bbox() const override {
        ScalarBoundingBox3f result;
        for (size_t i = 0; i < m_sensors.size(); ++i)
            result.expand(m_sensors[i]->bbox());
        return result;
    }

    void parameters_changed(const std::vector<std::string> &keys) override {
        Base::parameters_changed(keys);
        validate_shutter_intervals();
    }

    void traverse(TraversalCallback *cb) override {
        Base::traverse(cb);
        std::string id;
        for(size_t i = 0; i < m_sensors.size(); i++) {
            id = m_sensors.at(i)->id();
            if (id.empty() || string::starts_with(id, "_unnamed_"))
                id = "sensor" + std::to_string(i);
            cb->put(id, m_sensors.at(i), ParamFlags::NonDifferentiable);
        }
    }

    void traverse_cb(void *payload, const dr::TraverseVisitor &cb) override {
        // Only traverse the scene for frozen functions, since accidentally
        // traversing the scene in loops or vcalls can cause errors with variable
        // size mismatches, and backpropagation of gradients.
        if (cb.role != dr::TraverseRole::Freeze)
            return;

        Object::traverse_cb(payload, cb);
        size_t i = 0;
        dr::traverse_1(this->traverse_cb_fields_(), [&](auto &x) {
            dr::traverse_fn(x, payload, cb, this->traverse_cb_names_[i++]);
        });

        dr::traverse_fn(m_sensors_dr, payload, cb, "m_sensors_dr");
        dr::traverse_fn(m_sensors, payload, cb, "m_sensors");
    }

    MI_DECLARE_CLASS(BatchSensor)
private:
    void validate_shutter_intervals() const {
        for (const auto &sensor : m_sensors) {
            if (sensor->has_shutter_profile() &&
                (sensor->shutter_open() != this->shutter_open() ||
                 sensor->shutter_open_time() != this->shutter_open_time()))
                Throw("BatchSensor: a child using rolling shutter or "
                      "shutter_table must use the batch shutter interval.");
        }
    }

    std::vector<ref<Shape>> m_shapes;
    std::vector<ref<Base>> m_sensors;
    DynamicBuffer<SensorPtr> m_sensors_dr;
    mutable UInt32 m_last_index;
};

MI_EXPORT_PLUGIN(BatchSensor)
NAMESPACE_END(mitsuba)
