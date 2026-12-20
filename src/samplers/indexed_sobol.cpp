#include <mitsuba/core/properties.h>
#include <mitsuba/render/sampler.h>

#include "sobol-sequence-16.h"

/**!

.. _sampler-indexed-sobol:

Indexed Sobol sampler (:monosp:`indexed_sobol`)
-----------------------------------------------

This JIT sampler uses a distinct scramble per pixel, seed and dimension.
Use the same seed for consecutive pieces of one render. To resume a sequence,
set :monosp:`sample_offset` to the number of samples already taken per pixel.
Use different seeds for independent renders. The first 65,536 samples in each
of the first 128 dimensions use Sobol points. Later samples and dimensions
use pseudorandom values.

The default layout is an uncropped film in row-major order. For unbordered
tiles set :monosp:`film_width`, :monosp:`tile_width`, :monosp:`origin_x`
and :monosp:`origin_y` in pixels. If the first row changes between replays,
also set :monosp:`film_height` and :monosp:`tile_height`. Every wavefront
must cover a whole number of pixels and tile rows. Coordinates and sample
indices must fit in unsigned 32-bit integers.

During frozen rendering, keep the wavefront layout and :monosp:`sample_count`
fixed. Include every recorded pass in that count. Update :monosp:`sample_offset`
and the optional dynamic :monosp:`origin_y` through the parameter map before
seeding the next render.

*/
NAMESPACE_BEGIN(mitsuba)

namespace {
const auto low_points = make_low_points();
const auto high_points = make_high_points();
}

template <typename Float, typename Spectrum>
class IndexedSobolSampler final : public Sampler<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sampler, m_base_seed, m_dimension_index, m_sample_count,
                   m_wavefront_size, m_samples_per_wavefront)
    MI_IMPORT_TYPES()

    IndexedSobolSampler(const Properties &props) : Base(props),
        m_film_width(props.get<uint32_t>("film_width", 0)),
        m_tile_width(props.get<uint32_t>("tile_width", m_film_width)),
        m_origin_x(props.get<uint32_t>("origin_x", 0)),
        m_origin_y(props.get<uint32_t>("origin_y", 0)),
        m_film_height(props.get<uint32_t>("film_height", 0)),
        m_tile_height(props.get<uint32_t>("tile_height", 0)),
        m_first_sample(props.get<uint32_t>("sample_offset", 0)),
        m_offset(dr::opaque<UInt32>(m_first_sample)) {
        if (m_origin_x > m_film_width || m_tile_width > m_film_width - m_origin_x ||
            (!m_tile_width && (m_film_width || m_origin_y || m_tile_height)) ||
            (!m_film_height != !m_tile_height) || !valid_origin(m_origin_y))
            Throw("Indexed Sobol requires a valid unbordered film tile.");
        m_committed_y = m_origin_y;
        m_validated_offset = dr::opaque<UInt32>(m_first_sample);
        m_pixel_origin = dr::opaque<UInt32>(m_origin_y * m_film_width + m_origin_x);
        set_sample_count(m_sample_count);
        if constexpr (dr::is_jit_v<Float>) {
            m_low_table = dr::load<UInt32>(low_points.data(), low_points.size());
            m_high_table = dr::load<UInt32>(high_points.data(), high_points.size());
        } else {
            Throw("Indexed Sobol requires a JIT variant.");
        }
    }

    void traverse(TraversalCallback *cb) override {
        Base::traverse(cb);
        cb->put("sample_offset", m_offset, ParamFlags::NonDifferentiable);
        if (m_tile_height)
            cb->put("origin_y", m_origin_y, ParamFlags::NonDifferentiable);
    }

    void parameters_changed(const std::vector<std::string> & /*keys*/ = {}) override {
        // Validate edits here, outside a frozen render. Restore both old
        // values if either edit is invalid, including multi-lane offsets.
        bool scalar = dr::width(m_offset) == 1;
        uint32_t first = scalar ? dr::slice(m_offset) : 0;
        if (!scalar || !valid_range(first, m_sample_count) || !valid_origin(m_origin_y)) {
            m_origin_y = m_committed_y;
            m_offset = dr::opaque<UInt32>(m_first_sample);
            Throw("Indexed Sobol received an invalid origin or sample range.");
        }
        if (m_origin_y != m_committed_y) {
            m_committed_y = m_origin_y;
            m_pixel_origin = dr::opaque<UInt32>(m_origin_y * m_film_width + m_origin_x);
        }
        // An edit through the traversal API may be pending when another
        // key fails type conversion. Seed only from independently validated
        // state so an incomplete update cannot wrap the sample ordinal.
        if (m_first_sample != first) {
            m_first_sample = first;
            m_validated_offset = dr::opaque<UInt32>(first);
        }
    }

    void set_sample_count(uint32_t count) override {
        if (!valid_range(m_first_sample, count))
            Throw("Indexed Sobol requires a nonempty UInt32 sample range.");
        m_sample_count = count;
    }

    void seed(UInt32 seed, uint32_t width = (uint32_t) -1) override {
        Base::seed(seed, width);
        if (!m_wavefront_size || !m_samples_per_wavefront ||
            m_wavefront_size % m_samples_per_wavefront ||
            m_sample_count % m_samples_per_wavefront ||
            dr::width(seed) != 1)
            Throw("Indexed Sobol requires complete pixels, one seed and one offset.");
        UInt32 lane = dr::arange<UInt32>(m_wavefront_size);
        UInt32 local = lane / m_samples_per_wavefront;
        UInt32 pixel = local;
        if (m_tile_width) {
            uint32_t pixels = m_wavefront_size / m_samples_per_wavefront;
            uint64_t last_row = (uint64_t) m_committed_y + pixels / m_tile_width - 1;
            if (pixels % m_tile_width ||
                (m_tile_height && pixels / m_tile_width != m_tile_height) ||
                last_row > (0xffffffffu - m_origin_x - (m_tile_width - 1)) / m_film_width)
                Throw("Indexed Sobol received an invalid tile extent.");
            UInt32 row = local / m_tile_width;
            // Keep the crop origin out of compiled kernels across tiles.
            pixel += row * (m_film_width - m_tile_width) + m_pixel_origin;
        }
        UInt32 root = seed + m_base_seed;
        dr::make_opaque(root);
        m_scramble = sample_tea_32(pixel, root).first;
        m_ordinal = (lane - local * m_samples_per_wavefront) + m_validated_offset;
        // Direct callers may keep advancing to the last complete UInt32
        // group. A frozen recording can replay with a different offset.
        // Bound its passes by the same count validated on each host edit.
        m_remaining = jit_flag(JitFlag::FreezingScope)
                        ? m_sample_count
                        : (uint64_t(1) << 32) - m_first_sample;
        m_group = m_samples_per_wavefront;
    }

    void advance() override {
        Base::advance();
        // The rendering loop advances once after the last pass as well.
        if (m_remaining >= m_group) {
            m_remaining -= m_group;
            if (m_remaining >= m_group)
                m_ordinal += m_group;
        }
    }

    Float next_1d(Mask active = true) override { return draw(active); }

    Point2f next_2d(Mask active = true) override {
        Float u = draw(active);
        Float v = draw(active);
        return Point2f(u, v);
    }

    ref<Sampler<Float, Spectrum>> clone() override { return new IndexedSobolSampler(*this); }
    ref<Sampler<Float, Spectrum>> fork() override { return clone(); }

    void schedule_state() override {
        Base::schedule_state();
        dr::schedule(m_ordinal, m_scramble, m_low_table, m_high_table);
    }

    void traverse_cb(void *payload, const drjit::TraverseVisitor &cb) override {
        if (cb.role == drjit::TraverseRole::Freeze) {
            Base::traverse_cb(payload, cb);
            drjit::traverse_fn(m_validated_offset, payload, cb, "m_validated_offset");
            drjit::traverse_fn(m_pixel_origin, payload, cb, "m_pixel_origin");
        } else
            drjit::traverse_fn(m_dimension_index, payload, cb, "m_dimension_index");
        drjit::traverse_fn(m_ordinal, payload, cb, "m_ordinal");
        drjit::traverse_fn(m_scramble, payload, cb, "m_scramble");
        drjit::traverse_fn(m_low_table, payload, cb, "m_low_table");
        drjit::traverse_fn(m_high_table, payload, cb, "m_high_table");
    }

    std::string to_string() const override { return "IndexedSobolSampler[]"; }

    MI_DECLARE_CLASS(IndexedSobolSampler)

private:
    bool valid_origin(uint32_t y) const {
        // In the static case seed() checks the final row once the
        // wavefront extent is known. Check the first row here as well.
        return (!m_tile_height || (y <= m_film_height && m_tile_height <= m_film_height - y)) &&
               (!m_tile_width ||
                uint64_t(y) + (m_tile_height ? m_tile_height - 1 : 0) <=
                (0xffffffffu - m_origin_x - (m_tile_width - 1)) / m_film_width);
    }

    static bool valid_range(uint32_t first, uint32_t count) {
        return count && count - 1 <= 0xffffffffu - first;
    }

    Float draw(Mask active) {
        if (!m_group || m_remaining < m_group)
            Throw("Indexed Sobol exhausted its sample range.");
        if constexpr (dr::is_jit_v<Float>) {
            UInt32 dimension = m_dimension_index++;
            // The low bit of the key flips the first Sobol digit. Simply
            // adding an odd stride would correlate these flips perfectly
            // across dimensions. Mix all bits first (Wellons, lowbias32).
            UInt32 key = m_scramble + dimension * 0x9e3779b9u;
            key = (key ^ (key >> 16)) * 0x7feb352du;
            key = (key ^ (key >> 15)) * 0x846ca68bu;
            key ^= key >> 16;
            Mask tabulated = dimension < dimensions && m_ordinal < samples;
            UInt32 low = (m_ordinal & (low_count - 1)) * dimensions + dimension;
            UInt32 high = (m_ordinal >> low_bits) * dimensions + dimension;
            UInt32 value = dr::gather<UInt32>(m_low_table, low, active && tabulated) ^
                           dr::gather<UInt32>(m_high_table, high, active && tabulated);

            // Burley's fast Owen scramble (JCGT 9(4), 2020).
            const UInt32 reversed = dr::brev(value);
            UInt32 mixed = (reversed ^ (reversed * 0x3d20adeau)) + key;
            mixed *= (key >> 16) | 1u;
            mixed ^= mixed * 0x05526c56u;
            mixed ^= mixed * 0x53a22864u;
            UInt32 bits = dr::select(tabulated, dr::brev(mixed), sample_tea_32(m_ordinal, key).first);
            return dr::select(active, Float(bits >> 8) * 0x1p-24f, 0.f);
        } else {
            Throw("Indexed Sobol requires a JIT variant.");
        }
    }

    uint32_t m_film_width, m_tile_width, m_origin_x, m_origin_y;
    uint32_t m_film_height, m_tile_height, m_first_sample, m_committed_y,
             m_group = 0;
    uint64_t m_remaining = 0;
    UInt32 m_offset, m_validated_offset, m_pixel_origin, m_ordinal, m_scramble,
           m_low_table, m_high_table;
};

MI_EXPORT_PLUGIN(IndexedSobolSampler)
NAMESPACE_END(mitsuba)
