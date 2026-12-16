#pragma once

#include <mitsuba/render/emitter.h>
#include <mitsuba/render/field.h>
#include <mitsuba/render/scene.h>
#include "skin_rgb.h"

NAMESPACE_BEGIN(mitsuba)

/** Owner-local transport for the isolated CUDA RGB Random Walk Skin closure.
 *  The path integrator owns the external surface vertex and its light sampling.
 */
template <typename Float, typename Spectrum> class SkinPathTransport {
public:
    MI_IMPORT_TYPES(Scene, Sampler, Shape, ShapePtr, Field)

    using Color = skin_rgb::RGB<Float>;
    using Vec3 = skin_rgb::Vec3<Float>;

    explicit SkinPathTransport(const Properties &props) {
        m_owner = props.get<std::string>("skin_owner");
        m_color = props.get<ScalarVector3f>("color", ScalarVector3f(.8f, .35f, .2f));
        if (props.has_property("entry_color"))
            m_entry_color = props.get_surface_field<Field>("entry_color");
        if (props.has_property("normal"))
            m_normal = props.get_surface_field<Field>("normal");
        m_bump_correction = props.get<bool>("bump_map_correction", true);
        m_radius = props.get<ScalarVector3f>("radius", ScalarVector3f(1.f, .2f, .1f));
        m_layer = props.get<ScalarVector3f>("layer_weight", ScalarVector3f(1.f));
        m_scale = props.get<ScalarFloat>("scale", 1.f);
        m_ior = props.get<ScalarFloat>("ior", 1.4f);
        m_weight = props.get<ScalarFloat>("weight", 1.f);
        m_pick = props.get<ScalarFloat>("pick_probability", 1.f);
        if (m_owner.empty() || !(m_pick > 0.f && m_pick <= 1.f) ||
            !dr::all(m_radius * m_scale >= 1.e-8f))
            Throw("The Skin path needs an owner, positive world radii and a valid closure probability");
        if (m_pick != 1.f || m_weight != 1.f || dr::any(m_layer != 1.f))
            Throw("The Skin path currently requires an unlayered, fully selected Skin closure");
    }

    const Shape *find_owner(const Scene *scene) const {
        const Shape *owner = nullptr;
        for (const auto &shape : scene->shapes()) {
            if (shape->id() == m_owner) {
                if (owner)
                    Throw("Skin path owner IDs must be unique");
                owner = shape.get();
            }
        }
        if (!owner || !owner->is_mesh() || !owner->local_ray_queries() || owner->is_emitter())
            Throw("Skin path owner must be an opted-in non-emissive direct triangle mesh");

        return owner;
    }

    struct Exit {
        SurfaceInteraction3f si;
        Vec3 normal;
        Color throughput;
        Mask escaped;
    };

    Exit walk(const Scene *scene, Sampler *sampler, const Ray3f &ray,
              const PreliminaryIntersection3f &primary, SurfaceInteraction3f entry,
              const Shape *owner, const Color &incoming, Mask active) const {
        constexpr uint32_t exit_mask = +RayMask::Secondary | +RayMask::Diffuse;
        UInt32 owner_index(scene->shape_index(owner));
        faceforward(entry, -ray.d, active);
        if (m_entry_color || m_normal)
            entry.compute_footprint(ray, active);
        Color color = m_entry_color ? Color(m_entry_color->eval_3(entry, active)) : Color(m_color);
        auto coeff = skin_rgb::coefficients(
            color, Color(m_radius), Float(m_scale), Float(m_ior),
            Color(1.f), Color(m_layer), Float(m_weight), Float(m_pick));
        active &= coeff.active;
        Vec3 n(entry.sh_frame.n), ng(entry.n), wi(entry.to_world(entry.wi));
        active &= dr::dot(ng, wi) > 0.f;
        auto inward = skin_rgb::sample_entry(wi, closure_normal(entry, active), ng, coeff.eta,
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
                    inside, owner_index, 0.f, s.active, skip);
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
        if (m_normal)
            exit.compute_footprint(outside, escaped);
        // Cycles evaluates the exiting material. In the bounded single-Skin
        // case, another slot has no BSSRDF bump and uses its own smooth normal.
        Mask skin_exit = escaped && (state.exit.shape == ShapePtr(owner));
        Vec3 exit_normal(exit.sh_frame.n);
        if (m_normal)
            exit_normal = dr::select(skin_exit, closure_normal(exit, skin_exit), exit_normal);
        if (m_entry_color && m_normal) {
            // With one Skin closure, a missing exit closure uses the smooth normal.
            Color exit_color(m_entry_color->eval_3(exit, skin_exit));
            auto exit_coeff = skin_rgb::coefficients(
                exit_color, Color(m_radius), Float(m_scale), Float(m_ior),
                Color(1.f), Color(m_layer), Float(m_weight), Float(m_pick));
            exit_normal = dr::select(exit_coeff.active, exit_normal, Vec3(exit.sh_frame.n));
        }

        return { exit, exit_normal, state.throughput, escaped };
    }

    auto eval(const Exit &exit, const Vector3f &direction) const {
        auto diffuse = skin_rgb::evaluate_exit(exit.normal, Vec3(direction));
        return std::make_pair(diffuse.value_cosine * shadowing(exit, Vec3(direction)), diffuse.pdf);
    }

    std::pair<BSDFSample3f, Spectrum> sample(const Exit &exit, const Point2f &random,
                                           Mask active) const {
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
    std::string m_owner;
    ScalarVector3f m_color, m_radius, m_layer;
    ref<Field> m_entry_color, m_normal;
    bool m_bump_correction;
    ScalarFloat m_scale, m_ior, m_weight, m_pick;

    Vec3 closure_normal(const SurfaceInteraction3f &si, Mask active) const {
        Vec3 n(si.sh_frame.n);
        if (m_normal) {
            Vec3 mapped = 2.f * Vec3(m_normal->eval_3(si, active)) - 1.f;
            Float norm2 = dr::squared_norm(mapped);
            n = Vec3(si.to_world(Vector3f(dr::select(norm2 > 1e-20f,
                mapped * dr::rsqrt(dr::maximum(norm2, 1e-20f)), Vec3(0.f, 0.f, 1.f)))));
        }

        if (!m_bump_correction)
            return n;

        // Cycles corrects the closure normal independently of the shading normal
        // used to guide the random walk.
        Vec3 ng(si.n), wi(si.to_world(si.wi));
        Float iz = dr::dot(wi, ng);
        Float threshold = dr::minimum(.9f * iz, .01f);
        Mask correct = active && iz >= 0.f &&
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

    Float shadowing(const Exit &exit, const Vec3 &direction) const {
        return m_normal ? skin_rgb::exit_shadowing(Vec3(exit.si.sh_frame.n), exit.normal,
                                                   direction, m_bump_correction) : Float(1.f);
    }
};

NAMESPACE_END(mitsuba)
