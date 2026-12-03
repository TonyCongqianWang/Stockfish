/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef NNUE_RESIDUAL_ARCHITECTURE_H_INCLUDED
#define NNUE_RESIDUAL_ARCHITECTURE_H_INCLUDED

#include <algorithm>
#include <array>

#include "layers/affine_transform.h"
#include "layers/affine_transform_sparse_input.h"
#include "nnue_common.h"

namespace Stockfish::Eval::NNUE {

template<IndexType Inputs, IndexType Width, int Depth = 4>
struct ResidualArchitecture {
    static_assert(Width == 16 || Width == 32);
    static constexpr auto TransformedFeatureDimensions = Inputs;
    static_assert(Depth >= 2);
    static constexpr auto HiddenDimensions = [] {
        std::array<IndexType, Depth> sizes{};
        for (auto& size : sizes)
            size = Width;
        return sizes;
    }();
    static constexpr int       ScaleBits       = WeightScaleBits + 1;
    static constexpr IndexType ActivationWidth = Width * 2;

#if defined(USE_PAIR_ACTIVATIONS)
    static constexpr bool PackedActivations = true;
#else
    static constexpr bool PackedActivations = false;
#endif

    using First   = Layers::AffineTransformSparseInput<Inputs, Width, false>;
    using Hidden  = Layers::AffineTransform<ActivationWidth, Width, false, PackedActivations>;
    using Readout = Layers::AffineTransform<Depth * ActivationWidth, 1, false, PackedActivations>;

    struct alignas(CacheLineSize) ActivationBias {
        i32 square[Width];
        i32 linear[Width];

        bool read_parameters(std::istream& stream) {
            read_little_endian<i32>(stream, square, Width);
            read_little_endian<i32>(stream, linear, Width);
            // Allow ample headroom for the dot product before adding the bias.
            const auto inRange = [](i32 v) { return v >= -(1 << 29) && v <= (1 << 29); };
            return !stream.fail() && std::all_of(square, square + Width, inRange)
                && std::all_of(linear, linear + Width, inRange);
        }

        bool write_parameters(std::ostream& stream) const {
            write_little_endian<i32>(stream, square, Width);
            write_little_endian<i32>(stream, linear, Width);
            return !stream.fail();
        }

        void propagate(const i32* state, u8* output) const {
#if defined(USE_AVX512)
            const auto biased = [&](const i32* bias, IndexType offset) {
                return _mm512_add_epi32(_mm512_load_si512(state + offset),
                                        _mm512_load_si512(bias + offset));
            };
            const auto sqr = [](__m512i words) {
                return _mm512_srli_epi16(_mm512_mulhi_epi16(words, words), ScaleBits * 2 + 7 - 16);
            };
            const auto clip = [](__m512i words) {
                return _mm512_srli_epi16(_mm512_max_epi16(words, _mm512_setzero_si512()),
                                         ScaleBits);
            };
            if constexpr (Width == 16)
            {
                const auto words = _mm512_packs_epi32(biased(square, 0), biased(linear, 0));
                const auto both  = _mm512_mask_blend_epi16(0xf0f0f0f0, sqr(words), clip(words));
                _mm256_store_si256(reinterpret_cast<__m256i*>(output), _mm512_cvtsepi16_epi8(both));
            }
            else
            {
                const auto squared = sqr(_mm512_packs_epi32(biased(square, 0), biased(square, 16)));
                const auto clipped =
                  clip(_mm512_packs_epi32(biased(linear, 0), biased(linear, 16)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(output),
                                   _mm512_cvtsepi16_epi8(squared));
                _mm256_store_si256(reinterpret_cast<__m256i*>(output + Width),
                                   _mm512_cvtsepi16_epi8(clipped));
            }
#elif defined(USE_PAIR_ACTIVATIONS)
            const auto words = [&](const i32* bias, IndexType offset) {
                const auto biased = [&](IndexType i) {
                    return _mm256_add_epi32(
                      _mm256_load_si256(reinterpret_cast<const __m256i*>(state + i)),
                      _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i)));
                };
                return _mm256_packs_epi32(biased(offset), biased(offset + 8));
            };
            const auto sqr = [&](IndexType offset) {
                const auto w = words(square, offset);
                return _mm256_srli_epi16(_mm256_mulhi_epi16(w, w), ScaleBits * 2 + 7 - 16);
            };
            const auto clip = [&](IndexType offset) {
                return _mm256_srli_epi16(
                  _mm256_max_epi16(words(linear, offset), _mm256_setzero_si256()), ScaleBits);
            };
            const auto store = [&](IndexType offset, __m256i lo, __m256i hi) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(output + offset),
                                   _mm256_packs_epi16(lo, hi));
            };
            if constexpr (Width == 16)
                store(0, sqr(0), clip(0));
            else
            {
                store(0, sqr(0), sqr(16));
                store(Width, clip(0), clip(16));
            }
#else
            for (IndexType i = 0; i < Width; ++i)
            {
                const i32 s = std::clamp(state[i] + square[i], -32768, 32767);
                output[i]   = u8(std::min((s * s) >> (ScaleBits * 2 + 7), HiddenOneVal - 1));
                output[Width + i] =
                  u8(std::clamp((state[i] + linear[i]) >> ScaleBits, 0, HiddenOneVal - 1));
            }
#endif
        }
    };

    First                             first;
    std::array<Hidden, Depth - 1>     hidden;
    std::array<ActivationBias, Depth> activation;
    Readout                           readout;

    static constexpr u32 get_hash_value() {
        u32 hash = 0xEC42E90Du ^ (Inputs * 2);
        hash     = First::get_hash_value(hash) + 0x538D24C7u;
        for (int layer = 1; layer < Depth; ++layer)
            hash = Hidden::get_hash_value(hash) + 0x538D24C7u;
        return Readout::get_hash_value(hash) ^ 0x43B6E672u;
    }

    bool read_parameters(std::istream& stream) {
        if (!first.read_parameters(stream) || !activation[0].read_parameters(stream))
            return false;
        for (int i = 1; i < Depth; ++i)
            if (!hidden[i - 1].read_parameters(stream) || !activation[i].read_parameters(stream))
                return false;
        return readout.read_parameters(stream);
    }

    bool write_parameters(std::ostream& stream) const {
        if (!first.write_parameters(stream) || !activation[0].write_parameters(stream))
            return false;
        for (int i = 1; i < Depth; ++i)
            if (!hidden[i - 1].write_parameters(stream) || !activation[i].write_parameters(stream))
                return false;
        return readout.write_parameters(stream);
    }

    i32 propagate(const TransformedFeatureType* transformedFeatures,
                  const NNZInfo<Inputs>&        nnzInfo) const {
        alignas(CacheLineSize) typename First::OutputBuffer   state;
        alignas(CacheLineSize) typename Readout::OutputBuffer score;
        alignas(CacheLineSize) u8                             values[Depth * ActivationWidth];

        first.propagate(transformedFeatures, state, nnzInfo);
        activation[0].propagate(state, values);
        for (int i = 1; i < Depth; ++i)
        {
            // State uses scale 128 and the new dot product uses 64. Seed the
            // dot product with half the state to average both terms in place.
            for (IndexType j = 0; j < Width; ++j)
                state[j] >>= 1;
            hidden[i - 1].template propagate<true>(values + (i - 1) * ActivationWidth, state);
            activation[i].propagate(state, values + i * ActivationWidth);
        }
        readout.propagate(values, score);

        constexpr i64 denominator = HiddenOneVal * (1 << ScaleBits);
        const i32     result      = score[0] + state[Width - 2] - state[Width - 1];
        return i32((i64(result) * (600 * OutputScale)) / denominator);
    }

    usize get_content_hash() const {
        usize h = 0;
        hash_combine(h, get_hash_value());
        hash_combine(h, first.get_content_hash());
        for (const auto& layer : hidden)
            hash_combine(h, layer.get_content_hash());
        for (const auto& bias : activation)
        {
            hash_combine(h, get_raw_data_hash(bias.square));
            hash_combine(h, get_raw_data_hash(bias.linear));
        }
        hash_combine(h, readout.get_content_hash());
        return h;
    }
};

}  // namespace Stockfish::Eval::NNUE

#endif  // NNUE_RESIDUAL_ARCHITECTURE_H_INCLUDED
