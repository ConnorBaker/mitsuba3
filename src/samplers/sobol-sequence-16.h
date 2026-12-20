#pragma once

#include <array>
#include <cstdint>

#include "sobol-directions-16.h"

static constexpr uint32_t samples = 1u << direction_count;
static constexpr uint32_t low_count = 1u << low_bits;

static std::array<uint32_t, dimensions * low_count> make_low_points() {
    std::array<uint32_t, dimensions * low_count> points{};
    for (uint32_t sample = 1; sample < low_count; ++sample) {
        uint32_t bit = 0;
        for (uint32_t remaining = sample; (remaining & 1u) == 0; remaining >>= 1)
            ++bit;
        for (uint32_t dimension = 0; dimension < dimensions; ++dimension)
            points[sample * dimensions + dimension] =
                points[(sample - 1) * dimensions + dimension] ^
                directions[bit * dimensions + dimension];
    }
    return points;
}

static std::array<uint32_t, dimensions * (samples / low_count)> make_high_points() {
    std::array<uint32_t, dimensions * (samples / low_count)> points{};
    for (uint32_t ordinal = 1; ordinal < samples / low_count; ++ordinal) {
        const uint32_t sample = ordinal << low_bits;
        const uint32_t gray = sample ^ (sample >> 1);
        // The high word's lowest bit can reach the low word through Gray coding.
        for (uint32_t bit = low_bits - 1; bit < direction_count; ++bit)
            if (gray & (1u << bit))
                for (uint32_t dimension = 0; dimension < dimensions; ++dimension)
                    points[ordinal * dimensions + dimension] ^= directions[bit * dimensions + dimension];
    }
    return points;
}
