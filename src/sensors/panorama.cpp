#include <mitsuba/render/sensor.h>
#include <mitsuba/core/bbox.h>

#include "aperture.h"
#include "panorama.h"

NAMESPACE_BEGIN(mitsuba)

/**!

.. _sensor-panorama:

Panoramic camera (:monosp:`panorama`)
-------------------------------------

This sensor implements the seven Cycles panorama projections. A zero-shift
central ray points along local +z. Film coordinates increase right and down.
All angles are in radians. Distances along rays are in scene units.

* :monosp:`projection` selects :monosp:`equirectangular` (default),
  :monosp:`central_cylindrical`, :monosp:`equiangular_cubemap_face`,
  :monosp:`mirrorball`, :monosp:`fisheye_equidistant`,
  :monosp:`fisheye_equisolid` or :monosp:`fisheye_lens_polynomial`.
* :monosp:`shift_x` and :monosp:`shift_y` are full-film offsets positive to
  the right and up. The film crop selects a subregion of that mapping.
* Equirectangular longitude and latitude limits are :monosp:`longitude_min`,
  :monosp:`longitude_max`, :monosp:`latitude_min` and :monosp:`latitude_max`.
  The default is the full sphere. The cylindrical model uses
  :monosp:`central_cylindrical_range_u_min` and its :monosp:`u_max` counterpart
  for longitude, the corresponding :monosp:`v_min` and :monosp:`v_max` for
  height, and :monosp:`central_cylindrical_radius` for radius.
* Fisheye models use :monosp:`fisheye_fov` (default π). Equisolid and
  polynomial models fit :monosp:`sensor_width` and :monosp:`sensor_height`
  in mm according to :monosp:`sensor_fit` (auto, horizontal or vertical) and
  :monosp:`pixel_aspect_ratio`. Equisolid uses :monosp:`fisheye_lens` in mm.
  The polynomial angle is minus the polynomial evaluated at the radius in mm,
  using :monosp:`fisheye_polynomial_k0` through :monosp:`fisheye_polynomial_k4`.
* :monosp:`near_clip` and :monosp:`far_clip` clip along each ray. An optional
  positive :monosp:`aperture_radius` focuses on a sphere at
  :monosp:`focus_distance` using the thin-lens aperture controls. Time
  sampling and animated poses follow the other camera sensors.

Reverse connections are available for pinholes with a single-valued radial
inverse. The model has no projective transformation matrix.
*/

template <typename Float, typename Spectrum>
class PanoramaCamera final : public Sensor<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sensor, m_film, m_resolution, m_needs_sample_3, m_cone_scale,
                   m_to_world, m_to_world_anim, world_transform,
                   traverse_world_transform, world_transform_string,
                   position_bounds, sample_rolling_shutter_time,
                   eval_rolling_shutter_weight, sample_wavelengths)
    MI_IMPORT_TYPES()

    using Mapping = PanoramaMapping<Float>;
    using Model = typename Mapping::Model;

    PanoramaCamera(const Properties &props) : Base(props), m_aperture(props) {
        m_projection = props.get<std::string>("projection", "equirectangular");
        if (m_projection == "equirectangular")
            m_map.model = Model::Equirectangular;
        else if (m_projection == "central_cylindrical")
            m_map.model = Model::Cylindrical;
        else if (m_projection == "equiangular_cubemap_face")
            m_map.model = Model::CubeFace;
        else if (m_projection == "mirrorball")
            m_map.model = Model::MirrorBall;
        else if (m_projection == "fisheye_equidistant")
            m_map.model = Model::Equidistant;
        else if (m_projection == "fisheye_equisolid")
            m_map.model = Model::Equisolid;
        else if (m_projection == "fisheye_lens_polynomial")
            m_map.model = Model::Polynomial;
        else
            Throw("Unknown panorama projection \"%s\".", m_projection);

        m_near = props.get<ScalarFloat>("near_clip", 1e-2f);
        m_far = props.get<ScalarFloat>("far_clip", 1e4f);
        m_aspect = props.get<ScalarFloat>("pixel_aspect_ratio", 1.f);
        m_map.shift_x = props.get<ScalarFloat>("shift_x", 0.f);
        m_map.shift_y = props.get<ScalarFloat>("shift_y", 0.f);
        m_radius = props.get<ScalarFloat>("aperture_radius", 0.f);
        m_focus = props.get<ScalarFloat>("focus_distance", m_far);

        if (m_map.model == Model::Equirectangular) {
            m_map.lon = props.get<ScalarFloat>("longitude_min", -Pi);
            m_right = props.get<ScalarFloat>("longitude_max", Pi);
            m_low = props.get<ScalarFloat>("latitude_min", -Pi / 2);
            m_high = props.get<ScalarFloat>("latitude_max", Pi / 2);
        } else if (m_map.model == Model::Cylindrical) {
            m_map.lon = props.get<ScalarFloat>("central_cylindrical_range_u_min", -Pi);
            m_right = props.get<ScalarFloat>("central_cylindrical_range_u_max", Pi);
            m_low = props.get<ScalarFloat>("central_cylindrical_range_v_min", -1.f);
            m_high = props.get<ScalarFloat>("central_cylindrical_range_v_max", 1.f);
            m_cylinder = props.get<ScalarFloat>("central_cylindrical_radius", 1.f);
        }

        if (is_fisheye())
            m_map.fov = props.get<ScalarFloat>("fisheye_fov", Pi);
        if (physical_sensor()) {
            m_fit = props.get<std::string>("sensor_fit", "auto");
            m_width = props.get<ScalarFloat>("sensor_width", 36.f);
            m_height = props.get<ScalarFloat>("sensor_height", 24.f);
            if (m_map.model == Model::Equisolid)
                m_map.lens = props.get<ScalarFloat>("fisheye_lens", 10.5f);
            else {
                // Blender 5.3.1 default coefficients from DNA_camera_types.h.
                constexpr double defaults[] = { -1.1735143712967577e-5,
                    -0.019988736953434998, -3.3525322965709175e-6,
                     3.099275275886036e-6, -2.6064646454854524e-8 };
                for (size_t i = 0; i < m_map.k.size(); ++i)
                    m_map.k[i] = props.get<ScalarFloat>(
                        "fisheye_polynomial_k" + std::to_string(i),
                        ScalarFloat(defaults[i]));
            }
        }
        update();
    }

    void traverse(TraversalCallback *cb) override {
        Base::traverse(cb);
        traverse_world_transform(cb);
        auto put = [&](std::string_view name, ScalarFloat &x) {
            cb->put(name, x, ParamFlags::NonDifferentiable);
        };
        put("near_clip", m_near);
        put("far_clip", m_far);
        put("pixel_aspect_ratio", m_aspect);
        put("shift_x", m_map.shift_x);
        put("shift_y", m_map.shift_y);
        put("aperture_radius", m_radius);
        put("focus_distance", m_focus);
        if (m_map.model == Model::Equirectangular) {
            put("longitude_min", m_map.lon);
            put("longitude_max", m_right);
            put("latitude_min", m_low);
            put("latitude_max", m_high);
        } else if (m_map.model == Model::Cylindrical) {
            put("central_cylindrical_range_u_min", m_map.lon);
            put("central_cylindrical_range_u_max", m_right);
            put("central_cylindrical_range_v_min", m_low);
            put("central_cylindrical_range_v_max", m_high);
            put("central_cylindrical_radius", m_cylinder);
        }
        if (is_fisheye())
            put("fisheye_fov", m_map.fov);
        if (physical_sensor()) {
            put("sensor_width", m_width);
            put("sensor_height", m_height);
            if (m_map.model == Model::Equisolid)
                put("fisheye_lens", m_map.lens);
            else
                for (size_t i = 0; i < m_map.k.size(); ++i)
                    put("fisheye_polynomial_k" + std::to_string(i), m_map.k[i]);
        }
    }

    void parameters_changed(const std::vector<std::string> &keys) override {
        Base::parameters_changed(keys);
        update();
    }

    std::pair<Ray3f, Spectrum> sample_ray(Float time, Float wavelength_sample,
                                         const Point2f &position_sample,
                                         const Point2f &aperture_sample,
                                         Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::EndpointSampleRay, active);

        Point2f uv = (position_sample * m_resolution + ScalarVector2f(m_film->crop_offset()))
                     / ScalarVector2f(m_film->size());
        auto projection = m_map.project(uv);
        active &= projection.valid;
        Vector3f direction = dr::select(active, projection.direction, Vector3f(0, 0, 1));
        Point3f origin(0.f);
        if (m_needs_sample_3) {
            // The aperture is tangent to the chief ray. Cycles uses the
            // projection of its local +x axis as its first tangent.
            bool mirror = m_map.model == Model::MirrorBall;
            Vector3f axis = mirror ? Vector3f(-1, 0, 0) : Vector3f(0, 0, 1);
            Vector3f u = axis - direction * dr::dot(axis, direction);
            Float length2 = dr::squared_norm(u);
            Mask stable = length2 > 1e-12f;
            u *= dr::rsqrt(dr::select(stable, length2, 1.f));
            u = dr::select(stable, u, Vector3f(0, 1, 0));
            Vector3f v = dr::cross(direction, u);
            if (mirror)
                v = -v;
            Point2f p = m_aperture.sample(aperture_sample) * m_radius;
            origin = Point3f(-p.x() * u + p.y() * v);
            direction = dr::normalize(direction * m_focus - Vector3f(origin));
        }

        Ray3f ray;
        ray.time = sample_rolling_shutter_time(time, position_sample);
        auto [wavelengths, weight] = sample_wavelengths(
            dr::zeros<SurfaceInteraction3f>(), wavelength_sample, active);
        ray.wavelengths = wavelengths;
        AffineTransform4f transform = world_transform(ray.time);
        ray.d = transform * direction;
        ray.o = transform * origin + ray.d * m_near;
        ray.maxt = dr::select(active, Float(m_far - m_near), 0.f);
        ray.cone.spread = dr::sqrt(dr::select(active, projection.jacobian, 0.f)
                                  / m_film_area) * m_cone_scale;
        ray.cone.width = ray.cone.spread * m_near;
        return { ray, dr::select(active, weight, 0.f) };
    }

    std::pair<DirectionSample3f, Spectrum>
    sample_direction(const Interaction3f &it, const Point2f &sample,
                     Mask active) const override {
        if (m_needs_sample_3)
            Throw("Panorama reverse connections require a pinhole aperture.");
        if (m_map.model == Model::Polynomial && !m_map.invertible_polynomial())
            Throw("Panorama reverse connections require a nonnegative, "
                  "strictly increasing polynomial angle across the sensor.");

        AffineTransform4f transform = world_transform(it.time);
        Vector3f local(transform.inverse() * it.p);
        Float dist = dr::norm(local);
        active &= dist >= m_near && dist <= m_far;
        Float inv_dist = dr::rcp(dr::select(active, dist, 1.f));
        Vector3f d = dr::select(active, local * inv_dist, Vector3f(0, 0, 1));

        ScalarVector2f size(m_film->size()), offset(m_film->crop_offset());
        auto inside = [&](const Point2f &uv) {
            Point2f xy = uv * size - offset;
            return dr::all((xy >= -m_border) && (xy <= m_resolution + m_border));
        };
        Point2f uv = m_map.inverse(d, active);
        Mask visible = inside(uv);
        Float multiplicity = 1.f;
        if (m_map.model == Model::Equirectangular && m_folded) {
            Point2f other = m_map.inverse_angular(d, true);
            Mask second = inside(other);
            multiplicity = dr::select(visible && second, 2.f, 1.f);
            uv = dr::select(second && (!visible || sample.x() < 0.5f), other, uv);
            visible |= second;
        }
        auto projection = m_map.project(uv);
        active &= visible && projection.valid && projection.jacobian > 0.f;
        Point2f xy = uv * size - offset;
        Float shutter = eval_rolling_shutter_weight(it.time, xy / m_resolution);
        Float jacobian = dr::select(active, projection.jacobian, 1.f);
        Float value = multiplicity * shutter * dr::square(inv_dist) *
                      m_film_area / (jacobian * dr::prod(m_resolution));

        DirectionSample3f ds = dr::zeros<DirectionSample3f>();
        ds.time = it.time;
        ds.p = transform.translation();
        ds.d = dr::select(active, (ds.p - it.p) * inv_dist, Vector3f(0.f));
        ds.n = -ds.d;
        ds.uv = dr::select(active, xy, Point2f(0.f));
        ds.dist = dr::select(active, dist, 0.f);
        ds.delta = true;
        ds.pdf = dr::select(active, Float(1.f), 0.f);
        return { ds, Spectrum(dr::select(active, value, 0.f)) };
    }

    ScalarBoundingBox3f bbox() const override {
        ScalarBoundingBox3f bounds = position_bounds();
        if (m_needs_sample_3) {
            ScalarFloat extent = m_radius / std::min(ScalarFloat(1), m_aperture.ratio);
            bounds.min -= ScalarVector3f(extent);
            bounds.max += ScalarVector3f(extent);
        }
        return bounds;
    }

    std::string to_string() const override {
        std::ostringstream oss;
        oss << "PanoramaCamera[" << std::endl
            << "  projection = " << m_projection << "," << std::endl
            << "  near_clip = " << m_near << "," << std::endl
            << "  far_clip = " << m_far << "," << std::endl
            << "  to_world = " << world_transform_string() << std::endl << "]";
        return oss.str();
    }

    MI_DECLARE_CLASS(PanoramaCamera)
private:
    static constexpr ScalarFloat Pi = dr::Pi<ScalarFloat>;

    bool is_fisheye() const { return physical_sensor() || m_map.model == Model::Equidistant; }
    bool physical_sensor() const {
        return m_map.model == Model::Equisolid || m_map.model == Model::Polynomial;
    }

    void update() {
        if (m_to_world.scalar().has_scale() ||
            (m_to_world_anim && m_to_world_anim->has_scale()))
            Throw("Scale factors in the camera-to-world transformation are not allowed!");
        auto positive = [](ScalarFloat x) { return std::isfinite(x) && x > 0; };
        if (!positive(m_near) || !positive(m_far) || m_near >= m_far)
            Throw("Expected 0 < near_clip < far_clip.");
        if (!positive(m_aspect) || !std::isfinite(m_map.shift_x) ||
            !std::isfinite(m_map.shift_y))
            Throw("Expected a positive pixel_aspect_ratio and finite shift.");
        if (!std::isfinite(m_radius) || m_radius < 0 || !positive(m_focus))
            Throw("Expected a nonnegative aperture_radius and positive focus_distance.");
        m_needs_sample_3 = m_radius > 0;

        ScalarVector2f size(m_film->size());
        m_film_area = dr::prod(size);
        m_border = m_film->sample_border() ? m_film->rfilter()->border_size() : 0;
        if (m_map.model == Model::Equirectangular || m_map.model == Model::Cylindrical) {
            if (!positive(m_cylinder))
                Throw("Expected a positive central_cylindrical_radius.");
            m_map.lon_span = m_right - m_map.lon;
            m_map.bottom = m_low / m_cylinder;
            m_map.height = (m_high - m_low) / m_cylinder;
            if (!std::isfinite(m_map.lon_span) || m_map.lon_span == 0 ||
                std::abs(m_map.lon_span) > 2 * Pi + 1e-6f ||
                !std::isfinite(m_map.height) || m_map.height == 0)
                Throw("Expected nonempty panorama ranges and at most one longitude revolution.");
            if (m_map.model == Model::Equirectangular) {
                if (std::max(std::abs(m_high), std::abs(m_low)) > Pi / 2 + 1e-6f)
                    Throw("Expected latitudes within [-pi/2, pi/2].");
                ScalarFloat dy = m_map.shift_y * m_map.height;
                m_folded = std::max(std::abs(m_low + dy), std::abs(m_high + dy))
                         + std::abs(m_map.height) * m_border / size.y() > Pi / 2;
            }
        }
        if (is_fisheye() && (!positive(m_map.fov) || m_map.fov > 2 * Pi + 1e-6f))
            Throw("Expected fisheye_fov in (0, 2*pi].");
        if (physical_sensor()) {
            if (m_fit != "auto" && m_fit != "horizontal" && m_fit != "vertical")
                Throw("Unknown sensor_fit \"%s\".", m_fit);
            if (!positive(m_width) || !positive(m_height) || !positive(m_map.lens))
                Throw("Expected positive sensor dimensions and fisheye_lens.");
            ScalarFloat aspect = size.x() * m_aspect / size.y();
            bool horizontal = m_fit == "horizontal" || (m_fit == "auto" && aspect > 1);
            ScalarFloat extent = m_fit == "vertical" ? m_height : m_width;
            m_map.width_mm = horizontal ? extent : extent * aspect;
            m_map.height_mm = horizontal ? extent / aspect : extent;
            m_map.max_radius = std::hypot(
                (0.5f + std::abs(m_map.shift_x) + m_border / size.x()) * m_map.width_mm,
                (0.5f + std::abs(m_map.shift_y) + m_border / size.y()) * m_map.height_mm);
            for (ScalarFloat k : m_map.k)
                if (!std::isfinite(k))
                    Throw("Expected finite fisheye polynomial coefficients.");
        }
    }

    Mapping m_map;
    CameraAperture<Float> m_aperture;
    std::string m_projection, m_fit;
    ScalarFloat m_near, m_far, m_aspect, m_radius, m_focus;
    ScalarFloat m_right = Pi, m_low = -Pi / 2, m_high = Pi / 2, m_cylinder = 1;
    ScalarFloat m_width = 36, m_height = 24, m_film_area = 1, m_border = 0;
    bool m_folded = false;
};

MI_EXPORT_PLUGIN(PanoramaCamera)
NAMESPACE_END(mitsuba)
