#pragma once

#include <mitsuba/render/emitter.h>
#include <mitsuba/render/field.h>
#include <mitsuba/render/mesh.h>
#include <mitsuba/render/scene.h>
#include "skin_rgb.h"

NAMESPACE_BEGIN(mitsuba)

/** Owner-local transport for the isolated CUDA RGB Random Walk Skin closure.
 *  The path integrator owns the external surface vertex and its light sampling.
 */
template <typename Float, typename Spectrum> class SkinPathTransport {
public:
    MI_IMPORT_TYPES(Scene, Sampler, Shape, ShapePtr, Field, FieldPtr, MeshPtr)

    using Color = skin_rgb::RGB<Float>;
    using Vec3 = skin_rgb::Vec3<Float>;

    explicit SkinPathTransport(const Properties &props, const std::string &suffix = {}) {
        auto key = [&](const char *name) { return name + suffix; };
        m_owner = props.get<ref<Shape>>(key("skin_owner"));
        m_color = props.get<ScalarVector3f>(key("color"), ScalarVector3f(.8f, .35f, .2f));
        if (props.has_property(key("entry_color")))
            m_entry_color = props.get_surface_field<Field>(key("entry_color"));
        if (props.has_property(key("normal")))
            m_normal = props.get_surface_field<Field>(key("normal"));
        m_bump_correction = props.get<bool>(key("bump_map_correction"), true);
        m_radius = props.get<ScalarVector3f>(key("radius"), ScalarVector3f(1.f, .2f, .1f));
        m_layer = props.get<ScalarVector3f>(key("layer_weight"), ScalarVector3f(1.f));
        m_shadow_geometry_offset = props.get<ScalarFloat>(key("skin_shadow_geometry_offset"), 0.f);
        if (!std::isfinite(m_shadow_geometry_offset) || m_shadow_geometry_offset < 0.f)
            Throw("Skin shadow geometry cutoff must be finite and nonnegative");
        m_has_shadow_geometry_frame = props.has_property(key("skin_shadow_geometry_frame"));
        if (m_has_shadow_geometry_frame) {
            const auto frame = props.get<ScalarAffineTransform4f>(key("skin_shadow_geometry_frame"));
            m_shadow_to_world = ScalarMatrix3f(frame.matrix);
            if (!(dr::det(m_shadow_to_world) > 0.f))
                Throw("Skin shadow geometry frame needs a nonsingular positive linear transform");
            m_shadow_to_local = dr::inverse(m_shadow_to_world);
        }
        m_scale = props.get<ScalarFloat>(key("scale"), 1.f);
        m_ior = props.get<ScalarFloat>(key("ior"), 1.4f);
        m_weight = props.get<ScalarFloat>(key("weight"), 1.f);
        m_pick = props.get<ScalarFloat>(key("pick_probability"), 1.f);
        m_mixed_specular = props.get<bool>(key("skin_specular_layer"), false);
        if (!m_owner || !(m_pick > 0.f && m_pick <= 1.f) ||
            !dr::all(m_radius * m_scale >= 1.e-8f))
            Throw("The Skin path needs an owner, positive world radii and a valid closure probability");
        if (m_pick != 1.f || m_weight != 1.f || dr::any(m_layer != 1.f))
            Throw("The Skin path currently requires an unlayered, fully selected Skin closure");
    }

    const Shape *find_owner(const Scene *scene) const {
        if (!scene->shape_index(m_owner.get()) || !m_owner->is_mesh() ||
            !m_owner->local_ray_queries() || m_owner->is_emitter())
            Throw("Skin path owner must be an opted-in non-emissive direct triangle mesh");

        return m_owner.get();
    }

    /// Data for one lane of the transport, or a table of scene-resident data.
    struct Parameters {
        UInt32 shape_id, owner_index, entry_color, normal, options;
        Color color, radius;
        Float scale, ior, shadow_geometry_offset;
        Matrix3f shadow_to_world, shadow_to_local;
        DRJIT_STRUCT(Parameters, shape_id, owner_index, entry_color, normal, options, color, radius,
                     scale, ior, shadow_geometry_offset, shadow_to_world, shadow_to_local)
    };

    static constexpr uint32_t CorrectBump = 1, MixedSpecular = 2;

    struct Owners {
        bool any_color = false, any_normal = false, any_mixed = false,
             any_shadow_offset = false, any_shadow_frame = false;
        size_t size;
        std::vector<Parameters> table;

        Owners(const Scene *scene, const std::vector<SkinPathTransport> &owners)
            : size(owners.size()) {
            table.reserve(size);
            std::vector<uint32_t> ids;
            ids.reserve(size);
            for (const auto &config : owners) {
                const Shape *shape = config.find_owner(scene);
                uint32_t id = jit_registry_id(shape);
                ids.push_back(id);
                any_color |= bool(config.m_entry_color);
                any_normal |= bool(config.m_normal);
                any_mixed |= config.m_mixed_specular;
                any_shadow_offset |= config.m_shadow_geometry_offset > 0.f;
                any_shadow_frame |= config.m_has_shadow_geometry_frame;
                uint32_t options = (config.m_bump_correction ? CorrectBump : 0u) |
                                   (config.m_mixed_specular ? MixedSpecular : 0u);
                // Use trace literals here. Uploading a host table from sample()
                // would introduce an untracked copy into a frozen render call.
                table.push_back({ id, scene->shape_index(shape),
                                  jit_registry_id(config.m_entry_color.get()),
                                  jit_registry_id(config.m_normal.get()), options,
                                  Color(config.m_color), Color(config.m_radius),
                                  Float(config.m_scale), Float(config.m_ior),
                                  Float(config.m_shadow_geometry_offset),
                                  Matrix3f(config.m_shadow_to_world), Matrix3f(config.m_shadow_to_local) });
            }
            std::sort(ids.begin(), ids.end());
            if (std::adjacent_find(ids.begin(), ids.end()) != ids.end())
                Throw("Skin path owners must refer to distinct scene shapes");
        }

        Parameters lookup(ShapePtr shape, Mask &active) const {
            UInt32 id = dr::reinterpret_array<UInt32>(shape);
            Parameters selected = table[0];
            Mask matched = id == selected.shape_id;
            for (size_t i = 1; i < size; ++i) {
                Mask use = id == table[i].shape_id;
                dr::masked(selected, use) = table[i];
                matched |= use;
            }
            active &= matched;
            return selected;
        }
    };

    struct Exit {
        SurfaceInteraction3f si;
        Vec3 normal;
        Color throughput;
        Mask escaped;
        Mask has_normal = false, correct_bump = false;
        Point2f barycentric = 0.f;
        Float shadow_geometry_offset = 0.f;
        Matrix3f shadow_to_world = dr::identity<Matrix3f>(),
                 shadow_to_local = dr::identity<Matrix3f>();
    };

    static Exit walk(const Scene *scene, Sampler *sampler, const Ray3f &ray,
              const PreliminaryIntersection3f &primary, SurfaceInteraction3f entry,
              const Owners &owners, const Parameters &config, const Color &incoming,
              const Color &layer, Float pick_probability, Mask active) {
        constexpr uint32_t exit_mask = +RayMask::Secondary | +RayMask::Diffuse;
        Mask has_color = config.entry_color != 0u, has_normal = config.normal != 0u;
        Mask correct_bump = (config.options & CorrectBump) != 0u;
        FieldPtr color_field = dr::reinterpret_array<FieldPtr>(config.entry_color);
        FieldPtr normal_field = dr::reinterpret_array<FieldPtr>(config.normal);
        faceforward(entry, -ray.d, active);
        if (owners.any_color || owners.any_normal)
            entry.compute_footprint(ray, active && (has_color || has_normal));
        Color color = config.color;
        if (owners.any_color)
            dr::masked(color, active && has_color) = Color(color_field->eval_3(entry, active && has_color));
        auto coeff = skin_rgb::coefficients(
            color, config.radius, config.scale, config.ior,
            Color(1.f), layer, Float(1.f), pick_probability);
        active &= coeff.active;
        Vec3 n(entry.sh_frame.n), ng(entry.n), wi(entry.to_world(entry.wi));
        active &= dr::dot(ng, wi) > 0.f;
        auto inward = skin_rgb::sample_entry(
            wi, closure_normal(entry, normal_field, active && has_normal,
                               active && correct_bump, owners.any_normal), ng, coeff.eta,
                                           skin_rgb::Vec2<Float>(sampler->next_2d(active)));
        active &= inward.active;

        Float alpha = dr::max(coeff.albedo);
        Float v = dr::rsqrt(1.f - dr::pow(alpha, 2.44294f - .0215813f * alpha + .578637f / alpha));
        active &= v > 1.f;
        Float phase_log = dr::log((v + 1.f) / dr::select(v > 1.f, v - 1.f, Float(1.f)));
        Color similarity_extinction = coeff.extinction - coeff.scattering + coeff.scattering;

        struct State {
            Point3f p;
            Vector3f direction;
            Color throughput;
            Float opposite;
            Bool have_opposite, active;
            UInt32 flight;
            PreliminaryIntersection3f exit;
            Sampler *sampler;
            DRJIT_STRUCT(State, p, direction, throughput, opposite, have_opposite,
                         active, flight, exit, sampler)
        } state{entry.p, Vector3f(inward.value), incoming * coeff.throughput, 0.f, false, active,
                0u, dr::zeros<PreliminaryIntersection3f>(), sampler};

        dr::tie(state) = dr::while_loop(
            dr::make_tuple(state), [](const State &s) { return s.active; },
            [&](State &s) {
                Bool initial = s.flight == 0u, interior = s.active && !initial;
                Bool similarity = s.flight > 9u;
                Color extinction = dr::select(similarity, similarity_extinction, coeff.extinction);
                Float guided_share = dr::select(similarity, Float(.75f), Float(.5f));
                auto channel = skin_rgb::sample_channel(
                    coeff.albedo, s.throughput, s.sampler->next_1d(s.active));
                Float u = s.sampler->next_1d(s.active);
                Float sigma = dr::select(channel.channel == 0u, extinction[0],
                               dr::select(channel.channel == 1u, extinction[1], extinction[2]));

                auto depth = dr::clip(dr::dot(Vec3(s.p - entry.p), -n), 0.f, s.opposite);
                Float back_share = dr::select(s.have_opposite,
                    dr::rcp(1.f + dr::exp((s.opposite - 2.f * depth) / v)), Float(0.f));
                Bool guided = (s.sampler->next_1d(interior) < guided_share) && interior;
                Bool backward = (s.sampler->next_1d(interior && s.have_opposite) < back_share) &&
                                s.have_opposite;
                Point2f phase = s.sampler->next_2d(interior);
                Float guide_cosine = v - (v + 1.f) * dr::exp(-phase.x() * phase_log);
                guide_cosine = dr::select(backward, -guide_cosine, guide_cosine);
                Vec3 guide_dir = direction_from_cosine(n, guide_cosine, phase.y()),
                     classic_dir = direction_from_cosine(Vec3(s.direction),
                                                        1.f - 2.f * phase.x(), phase.y());
                Float cosine = dr::select(guided, guide_cosine, dr::dot(classic_dir, n));
                Float forward_step = 1.f - cosine / v, backward_step = 1.f + cosine / v;
                sigma *= dr::select(guided,
                                    dr::select(backward, backward_step, forward_step), Float(1.f));
                dr::masked(s.direction, interior) = Vector3f(dr::select(guided, guide_dir, classic_dir));

                Float distance = -dr::log(1.f - u) / sigma;
                Float extent = dr::select(initial,
                     dr::maximum(distance, 10.f / dr::min(extinction)), distance);
                // The private query is half-open. Cycles permits equality
                // on later flights and tests a strict initial exit.
                Ray3f inside(s.p, s.direction, dr::next_float(extent),
                             ray.time, ray.wavelengths);
                UInt32 skip = dr::select(initial, primary.prim_index, UInt32(0xffffffffu));
                auto boundary = scene->ray_intersect_preliminary_local(
                    inside, config.owner_index, 0.f, s.active, skip);
                Mask hit = boundary.is_valid() && boundary.t <= extent;
                Mask escaped = hit && (!initial || boundary.t < distance);
                dr::masked(s.opposite, initial && hit) =
                    dr::dot(Vec3(inside(boundary.t) - entry.p), -n);
                s.have_opposite |= initial && hit;
                dr::masked(s.exit, escaped) = boundary;
                distance = dr::select(escaped, boundary.t, distance);

                Color transmission = dr::exp(-extinction * distance);
                Color pdf = dr::select(escaped, transmission, extinction * transmission);
                Color forward_pdf = density(extinction * forward_step, distance, escaped) *
                                    (2.f / ((v - cosine) * phase_log));
                Color backward_pdf = density(extinction * backward_step, distance, escaped) *
                                     (2.f / ((v + cosine) * phase_log));
                Color guide_pdf = forward_pdf + back_share * (backward_pdf - forward_pdf);
                pdf = dr::select(initial, pdf, pdf + guided_share * (guide_pdf - pdf));
                Float mixture = dr::dot(channel.probability, pdf);
                Bool weighted = mixture > 0.f && dr::isfinite(mixture);
                Color transport = dr::select(escaped, transmission, coeff.scattering * transmission);
                s.throughput *= dr::select(weighted, transport / dr::select(weighted, mixture, Float(1.f)),
                                           Color(0.f));
                s.p += s.direction * distance;
                ++s.flight;
                s.active &= !escaped && weighted && (s.flight < 256u) &&
                            (dr::max(s.throughput) >= 1.e-6f);
            }, "SkinPathTransport::walk()", -1);

        Mask escaped = state.exit.is_valid() && dr::any(state.throughput > 0.f);
        // Exit shading sees the outside ray with the selected hit and its UV.
        Float final_distance = dr::select(escaped, state.exit.t, Float(0.f));
        Ray3f outside(state.p + state.direction * final_distance, -state.direction,
                      ray.time, ray.wavelengths);
        // The Cycles exit ray carries the entry position differential and
        // zero direction differential through all owner-local flights.
        auto entry_cone = ray.cone.propagate(entry.t);
        outside.cone = { entry_cone.width, 0.f, entry_cone.scale_factor };
        auto exit = scene->compute_surface_interaction(
            outside, state.exit, +RayFlags::Default, escaped);
        exit.ray_mask = exit_mask;
        // Cycles face-forwards the arriving interface against the reversed
        // exit ray. A second material slot can start inside that interface.
        faceforward(exit, -outside.d, escaped);
        Vec3 exit_normal(exit.sh_frame.n);
        if (owners.any_normal) {
            exit.compute_footprint(outside, escaped && has_normal);
            // An ordinary boundary slot uses its own smooth exit normal.
            Mask skin_exit = escaped && has_normal &&
                             dr::reinterpret_array<UInt32>(state.exit.shape) == config.shape_id;
            exit_normal = dr::select(skin_exit, closure_normal(
                exit, normal_field, skin_exit, skin_exit && correct_bump, true), exit_normal);
            Mask mixed = (config.options & MixedSpecular) != 0u;
            if (owners.any_mixed) {
                auto [attenuation, mass, surface_mass] = exit.bsdf()->skin_mixture(exit, skin_exit && mixed);
                DRJIT_MARK_USED(attenuation);
                DRJIT_MARK_USED(surface_mass);
                exit_normal = dr::select(skin_exit && mixed && mass <= 0.f,
                                         Vec3(exit.sh_frame.n), exit_normal);
            }
            if (owners.any_color) {
                Mask check_color = skin_exit && !mixed && has_color;
                Color exit_color(color_field->eval_3(exit, check_color));
                auto exit_coeff = skin_rgb::coefficients(
                    exit_color, config.radius, config.scale, config.ior,
                    Color(1.f), Color(1.f), Float(1.f), Float(1.f));
                exit_normal = dr::select(check_color && !exit_coeff.active,
                                         Vec3(exit.sh_frame.n), exit_normal);
            }
        }

        return { exit, exit_normal, state.throughput, escaped, has_normal, correct_bump,
                 state.exit.prim_uv, config.shadow_geometry_offset,
                 config.shadow_to_world, config.shadow_to_local };
    }

    /** Modify only the shadow connection at an eligible smooth geometric exit.
     *  The emitter sample, PDFs and BSDF remain evaluated at the real exit.
     *  The smooth triangle envelope commutes with a uniform world transform.
     *  For other transforms, evaluate the envelope in the original mesh frame.
     */
    static void offset_shadow_reference(Interaction3f &ref, const Exit &exit,
                                        const Vector3f &direction, bool has_frame, Mask active) {
        Float cutoff = exit.shadow_geometry_offset;
        active &= exit.escaped && cutoff > 0.f;
        Float nl = dr::dot(exit.si.sh_frame.n, direction);
        Vector3f ng = dr::select(nl < 0.f, -exit.si.n, exit.si.n);
        nl = dr::abs(nl);
        Float ngl = dr::dot(ng, direction);
        Float inv_cutoff = dr::rcp(dr::select(active, cutoff, Float(1.f)));
        Float amount = dr::clip(dr::select(nl < cutoff, 2.f - (ngl + nl) * inv_cutoff,
                                         1.f - ngl * inv_cutoff), 0.f, 1.f);
        active &= amount > 0.f;
        if (dr::none_or<false>(active))
            return;

        MeshPtr mesh = dr::reinterpret_array<MeshPtr>(exit.si.shape);
        active &= mesh->has_normals(active) && !mesh->has_face_normals(active);
        const auto vertex = mesh->face_indices(exit.si.prim_index, active);
        Point3f v0 = mesh->vertex_position(vertex[0], active),
                v1 = mesh->vertex_position(vertex[1], active),
                v2 = mesh->vertex_position(vertex[2], active);
        Vector3f n0 = mesh->vertex_normal(vertex[0], active),
                 n1 = mesh->vertex_normal(vertex[1], active),
                 n2 = mesh->vertex_normal(vertex[2], active);

        Float v = exit.barycentric.x(), w = exit.barycentric.y(), u = 1.f - v - w;
        Vector3f edge01 = v1 - v0, edge02 = v2 - v0, edge12 = v2 - v1;
        if (has_frame) {
            edge01 = exit.shadow_to_local * edge01;
            edge02 = exit.shadow_to_local * edge02;
            edge12 = exit.shadow_to_local * edge12;
            Matrix3f normal_to_local = dr::transpose(exit.shadow_to_world);
            n0 = dr::normalize(normal_to_local * n0);
            n1 = dr::normalize(normal_to_local * n1);
            n2 = dr::normalize(normal_to_local * n2);
            ng = normal_to_local * ng;
        }
        Vector3f normal = n0 * u + n1 * v + n2 * w;
        Float a = dr::dot(n2 - n0, -edge02),
              b = dr::dot(n2 - n1, -edge12),
              c = dr::dot(n1 - n0, edge01);
        Float height = a * u * (u - 1.f) + (a + b + c) * u * v + b * v * (v - 1.f);
        Float sign = dr::select(dr::dot(normal, ng) > 0.f, Float(1.f), Float(-1.f));
        auto bound = [sign](const Vector3f &e1, const Vector3f &e2,
                            const Vector3f &point_to_corner, const Vector3f &n) {
            return dr::maximum(0.f, sign * dr::dot(point_to_corner, n) +
                dr::maximum(0.f, dr::maximum(sign * dr::dot(e1, n), sign * dr::dot(e2, n))));
        };
        // Relative coordinates avoid subtracting a world-space position after interpolation.
        Vector3f from0 = edge01 * v + edge02 * w,
                 from1 = from0 - edge01,
                 from2 = from0 - edge02;
        Float h0 = bound(edge01, edge02, -from0, n0),
              h1 = bound(-edge01, edge12, -from1, n1),
              h2 = bound(-edge02, -edge12, -from2, n2);
        height = sign * dr::maximum(dr::minimum(h0, dr::minimum(h1, h2)), .5f * sign * height);
        Vector3f displacement = normal * (amount * height);
        if (has_frame)
            displacement = exit.shadow_to_world * displacement;
        dr::masked(ref.p, active) += displacement;
        // Grazing rays below the geometric hemisphere may hit the original triangle.
        dr::masked(ref.p_err, active && ngl <= 0.f) = 0.f;
    }

    static auto eval(const Exit &exit, const Vector3f &direction) {
        auto diffuse = skin_rgb::evaluate_exit(exit.normal, Vec3(direction));
        return std::make_pair(diffuse.value_cosine * shadowing(exit, Vec3(direction)), diffuse.pdf);
    }

    static std::pair<BSDFSample3f, Spectrum> sample(const Exit &exit, const Point2f &random,
                                                  Mask active) {
        auto diffuse = skin_rgb::sample_exit(exit.normal, Vec3(exit.si.n),
                                              skin_rgb::Vec2<Float>(random));
        Float shadow = shadowing(exit, diffuse.value);
        Mask valid = active && diffuse.active && (shadow > 0.f);
        BSDFSample3f sample = dr::zeros<BSDFSample3f>();
        sample.wo = exit.si.to_local(Vector3f(diffuse.value));
        sample.pdf = dr::select(valid,
            skin_rgb::evaluate_exit(exit.normal, diffuse.value).pdf, Float(0.f));
        sample.eta = 1.f;
        sample.sampled_type = +BSDFFlags::DiffuseReflection;
        sample.sampled_roughness_squared = 1.f;
        return { sample, Spectrum(dr::select(valid, shadow, Float(0.f))) };
    }

private:
    ref<Shape> m_owner;
    ScalarVector3f m_color, m_radius, m_layer;
    ref<Field> m_entry_color, m_normal;
    bool m_bump_correction, m_mixed_specular;
    ScalarFloat m_scale, m_ior, m_weight, m_pick, m_shadow_geometry_offset;
    bool m_has_shadow_geometry_frame;
    ScalarMatrix3f m_shadow_to_world = dr::identity<ScalarMatrix3f>(),
                   m_shadow_to_local = dr::identity<ScalarMatrix3f>();

    static Vec3 closure_normal(const SurfaceInteraction3f &si, FieldPtr normal,
                               Mask mapped_active, Mask correction_active, bool any_normal) {
        Vec3 n(si.sh_frame.n);
        if (any_normal) {
            Vec3 mapped = 2.f * Vec3(normal->eval_3(si, mapped_active)) - 1.f;
            Float norm2 = dr::squared_norm(mapped);
            auto world = si.to_world(Vector3f(dr::select(norm2 > 1e-20f,
                mapped * dr::rsqrt(dr::maximum(norm2, 1e-20f)), Vec3(0.f, 0.f, 1.f))));
            n = dr::select(mapped_active, Vec3(world), n);
        }

        // Cycles corrects the closure normal independently of the shading normal
        // used to guide the random walk.
        Vec3 ng(si.n), wi(si.to_world(si.wi));
        Float iz = dr::dot(wi, ng);
        Float threshold = dr::minimum(.9f * iz, .01f);
        Mask correct = correction_active && iz >= 0.f &&
            dr::dot(ng, 2.f * dr::dot(n, wi) * n - wi) < threshold;
        Vec3 tangent = n - dr::dot(n, ng) * ng;
        Float tangent2 = dr::squared_norm(tangent);
        Vec3 x = dr::select(tangent2 > 0.f,
            tangent * dr::rsqrt(dr::select(tangent2 > 0.f, tangent2, Float(1.f))), n);
        Float ix = dr::dot(wi, x);
        Float a = dr::square(ix) + dr::square(iz);
        Float b = 2.f * (a + iz * threshold);
        Float c = dr::square(threshold + iz);
        Float root = dr::safe_sqrt(dr::square(b) - 4.f * a * c);
        Float nz2 = .25f * (b + dr::select(ix < 0.f, root, -root)) /
            dr::select(a > 0.f, a, Float(1.f));
        Vec3 corrected = dr::safe_sqrt(1.f - nz2) * x + dr::safe_sqrt(nz2) * ng;
        return dr::select(correct, corrected, n);
    }

    static Vec3 direction_from_cosine(const Vec3 &axis, const Float &cosine,
                                      const Float &turn) {
        auto frame = skin_rgb::basis(axis);
        auto [sine, phi_cosine] = dr::sincos(2.f * dr::Pi<Float> * turn);
        Float radial = dr::safe_sqrt(1.f - dr::square(cosine));
        return frame.x * (radial * phi_cosine) + frame.y * (radial * sine) + axis * cosine;
    }

    static Color density(const Color &extinction, const Float &distance, Mask hit) {
        Color transmission = dr::exp(-extinction * distance);
        return dr::select(hit, transmission, extinction * transmission);
    }


    static void faceforward(SurfaceInteraction3f &si, const Vector3f &wi, Mask active) {
        Mask back = active && dr::dot(si.n, wi) < 0.f;
        dr::masked(si.n, back) = -si.n;
        dr::masked(si.dp_du, back) = -si.dp_du;
        dr::masked(si.dp_dv, back) = -si.dp_dv;
        dr::masked(si.sh_frame.n, back) = -si.sh_frame.n;
        dr::masked(si.sh_frame.s, back) = -si.sh_frame.s;
        dr::masked(si.wi, back) = si.to_local(wi);
    }

    static Float shadowing(const Exit &exit, const Vec3 &direction) {
        return dr::select(exit.has_normal, skin_rgb::exit_shadowing(
            Vec3(exit.si.sh_frame.n), exit.normal, direction, exit.correct_bump), Float(1.f));
    }
};

NAMESPACE_END(mitsuba)
