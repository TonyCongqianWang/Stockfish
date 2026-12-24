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

#include "nnue_accumulator.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <new>
#include <type_traits>  // IWYU pragma: keep

#include "../bitboard.h"
#include "../misc.h"
#include "../position.h"
#include "../types.h"
#include "nnue_architecture.h"
#include "nnue_common.h"
#include "nnue_feature_transformer.h"  // IWYU pragma: keep
#include "simd.h"

namespace Stockfish::Eval::NNUE {

using namespace SIMD;

namespace {

template<bool Forward>
void update_accumulator_incremental(Color                       perspective,
                                    const FeatureTransformer&   featureTransformer,
                                    const Features::BoardState& before,
                                    const Features::BoardState& after,
                                    AccumulatorState&           target_state,
                                    const AccumulatorState&     computed);

void update_accumulator_incremental_both(const FeatureTransformer&   featureTransformer,
                                         const Features::BoardState& before,
                                         const Features::BoardState& after,
                                         AccumulatorState&           target_state,
                                         const AccumulatorState&     computed);

void update_accumulator_refresh_cache(Color                       perspective,
                                      const FeatureTransformer&   featureTransformer,
                                      const Position&             pos,
                                      const Features::BoardState& board,
                                      AccumulatorState&           accumulatorState,
                                      AccumulatorCaches&          cache);

}

const AccumulatorState& AccumulatorStack::latest() const noexcept { return accumulators[size - 1]; }

AccumulatorState& AccumulatorStack::mut_latest() noexcept { return accumulators[size - 1]; }

void AccumulatorStack::reset() noexcept {
    accumulators[0].dirtyPiece = {};
    new (&accumulators[0].dirtyThreats) DirtyThreats;
    new (&accumulators[0].dirtyPawnPairs) DirtyPawnPairs;
    accumulators[0].computed.fill(false);
    size = 1;
}

Dirties& AccumulatorStack::push(const Position& pos) noexcept {
    assert(size < MaxSize);
    auto& st = accumulators[size];
    st.computed.fill(false);
    st.before.set(pos);
    new (&st.dirtyThreats) DirtyThreats;
    new (&st.dirtyPawnPairs) DirtyPawnPairs;
    size++;
    return st;
}

void AccumulatorStack::pop() noexcept {
    assert(size > 1);
    size--;
}

void AccumulatorStack::evaluate(const Position&           pos,
                                const FeatureTransformer& featureTransformer,
                                // Silence spurious warning on GCC 10
                                [[maybe_unused]] AccumulatorCaches& cache) noexcept {
    accumulators[size].before.set(pos);

    const usize last_white = find_last_usable_accumulator(WHITE, size - 1);
    const usize last_black = find_last_usable_accumulator(BLACK, size - 1);

    if (accumulators[last_white].computed[WHITE] && accumulators[last_black].computed[BLACK])
        forward_update_incremental_both(featureTransformer, last_white, last_black);
    else
    {
        evaluate_side(WHITE, pos, featureTransformer, cache, last_white);
        evaluate_side(BLACK, pos, featureTransformer, cache, last_black);
    }
}

void AccumulatorStack::evaluate_side(Color                     perspective,
                                     const Position&           pos,
                                     const FeatureTransformer& featureTransformer,
                                     AccumulatorCaches&        cache,
                                     usize                     last_usable_accum) noexcept {

    if (accumulators[last_usable_accum].computed[perspective]
        || try_hybrid_update(perspective, pos, featureTransformer, cache, last_usable_accum))
        forward_update_incremental(perspective, featureTransformer, last_usable_accum, size);

    else
    {
        update_accumulator_refresh_cache(perspective, featureTransformer, pos,
                                         accumulators[size].before, mut_latest(), cache);
        backward_update_incremental(perspective, featureTransformer, last_usable_accum);
    }
}

// Find the earliest usable accumulator, this can either be a computed accumulator or the accumulator
// state just after a change that requires full refresh.
usize AccumulatorStack::find_last_usable_accumulator(Color perspective, usize idx) const noexcept {

    for (usize curr_idx = idx; curr_idx > 0; curr_idx--)
    {
        if (accumulators[curr_idx].computed[perspective])
            return curr_idx;

        // Threat feature set refreshes require a king move across the center, i.e.,
        // a subset of the piece-square refreshes
        if (PSQFeatureSet::requires_refresh(accumulators[curr_idx].dirtyPiece, perspective,
                                            accumulators[curr_idx].before,
                                            accumulators[curr_idx + 1].before))
            return curr_idx;
    }

    return 0;
}

void AccumulatorStack::forward_update_incremental(Color                     perspective,
                                                  const FeatureTransformer& featureTransformer,
                                                  const usize               begin,
                                                  const usize               end) noexcept {

    assert(begin < accumulators.size());
    assert(end <= size);
    assert(accumulators[begin].computed[perspective]);

    for (usize next = begin + 1; next < end; next++)
        update_accumulator_incremental<true>(
          perspective, featureTransformer, accumulators[next].before, accumulators[next + 1].before,
          accumulators[next], accumulators[next - 1]);
}

void AccumulatorStack::backward_update_incremental(Color                     perspective,
                                                   const FeatureTransformer& featureTransformer,
                                                   const usize               end) noexcept {

    assert(end < accumulators.size());
    assert(end < size);
    assert(latest().computed[perspective]);

    for (i64 next = i64(size) - 2; next >= i64(end); next--)
        update_accumulator_incremental<false>(
          perspective, featureTransformer, accumulators[next + 1].before,
          accumulators[next + 2].before, accumulators[next], accumulators[next + 1]);

    assert(accumulators[end].computed[perspective]);
}

void AccumulatorStack::forward_update_incremental_both(const FeatureTransformer& featureTransformer,
                                                       usize                     white_begin,
                                                       usize black_begin) noexcept {

    assert(white_begin < size);
    assert(black_begin < size);
    assert(accumulators[white_begin].computed[WHITE]);
    assert(accumulators[black_begin].computed[BLACK]);

    const usize shared_begin = std::max(white_begin, black_begin);

    // Catch up the lagging perspective, then traverse the common suffix once.
    forward_update_incremental(WHITE, featureTransformer, white_begin, shared_begin + 1);
    forward_update_incremental(BLACK, featureTransformer, black_begin, shared_begin + 1);

    for (usize next = shared_begin + 1; next < size; ++next)
        update_accumulator_incremental_both(featureTransformer, accumulators[next].before,
                                            accumulators[next + 1].before, accumulators[next],
                                            accumulators[next - 1]);

    assert(latest().computed[WHITE]);
    assert(latest().computed[BLACK]);
}

namespace {

constexpr IndexType Dimensions = FeatureTransformer::OutputDimensions;

// Rows of the piece-square and king feature weights, those have different base addresses
using RowList = ValueList<const i8*, PSQFeatureSet::MaxActiveDimensions + 32>;

template<typename IndexList>
sf_always_inline void append_rows(RowList& rows, const IndexList& indices, const i8* weights) {
    for (const auto index : indices)
        rows.push_back(&weights[usize(index) * Dimensions]);
}

#ifdef USE_RVV

struct Tiling {
    static constexpr int NumRegs = 1;
};

using Tile = vint16m8_t;

sf_always_inline Tile load_tile(IndexType j, const i16* data) {
    usize vl = __riscv_vsetvl_e16m8(Dimensions - j);
    return __riscv_vle16_v_i16m8(data + j, vl);
}

sf_always_inline void store_tile(IndexType j, i16* dest, Tile acc) {
    usize vl = __riscv_vsetvl_e16m8(Dimensions - j);
    __riscv_vse16_v_i16m8(dest + j, acc, vl);
}

sf_always_inline void increment_index(IndexType& j) { j += __riscv_vsetvl_e16m8(Dimensions - j); }

template<int sign>
sf_always_inline Tile apply(IndexType j, Tile acc, const i16* data) {
    static_assert(sign == +1 || sign == -1);
    usize      vl       = __riscv_vsetvl_e16m8(Dimensions - j);
    vint16m8_t data_vec = __riscv_vle16_v_i16m8(data, vl);
    if constexpr (sign == +1)
        acc = __riscv_vadd_vv_i16m8(acc, data_vec, vl);
    else
        acc = __riscv_vsub_vv_i16m8(acc, data_vec, vl);
    return acc;
}

template<int sign>
sf_always_inline Tile apply_feature_single(IndexType j, Tile acc, const i8* data) {
    static_assert(sign == +1 || sign == -1);
    usize     vl         = __riscv_vsetvl_e16m8(Dimensions - j);
    vint8m4_t weight_vec = __riscv_vle8_v_i8m4(data, vl);
    if constexpr (sign == +1)
        acc = __riscv_vwadd_wv_i16m8(acc, weight_vec, vl);
    else
        acc = __riscv_vwsub_wv_i16m8(acc, weight_vec, vl);
    return acc;
}

#else  // VECTOR or non VECTOR

    #ifdef VECTOR

using Tiling = SIMDTiling<Dimensions, Dimensions>;

    #else

// Group adjacent weights so the compiler can vectorize across accumulator lanes.
struct Tiling {
    static constexpr int NumRegs    = Is64Bit ? 32 : 16;
    static constexpr int TileHeight = NumRegs;
    static_assert(Dimensions % TileHeight == 0);
};

using vec_t    = i16;
using vec_i8_t = i8;

        #define vec_add_16(a, b) ((a) + (b))
        #define vec_sub_16(a, b) ((a) - (b))
        #define vec_convert_8_16(a) (i16(a))

    #endif

struct Tile {
    vec_t inner[Tiling::NumRegs];
    auto& operator[](int i) { return inner[i]; }
};

sf_always_inline Tile load_tile(IndexType j, const i16* data) {
    Tile  acc;
    auto* column = reinterpret_cast<const vec_t*>(&data[j]);
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; ++k)
        acc[k] = column[k];
    return acc;
}

sf_always_inline void store_tile(IndexType j, i16* dest, Tile acc) {
    auto* column = reinterpret_cast<vec_t*>(&dest[j]);
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; ++k)
        column[k] = acc[k];
}

sf_always_inline void increment_index(IndexType& j) { j += Tiling::TileHeight; }

template<int sign>
sf_always_inline Tile apply([[maybe_unused]] IndexType j, Tile acc, const i16* data) {
    const auto* column = reinterpret_cast<const vec_t*>(data);
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; ++k)
        if constexpr (sign == +1)
            acc[k] = vec_add_16(acc[k], column[k]);
        else
            acc[k] = vec_sub_16(acc[k], column[k]);
    return acc;
}

// The tile loops below walk all changed weight rows together, one tile at a time,
// and the hardware prefetcher doesn't keep up with that many rows. Prefetch the
// next tile of a row while its current tile is being added. On a row's last tile
// this hits the next row, which is harmless since prefetches never fault. Rows of
// only two tiles (AVX-512) get no lead time from this and are faster without it,
// and so are AMD Zen 1/2, which only get builds without pext.
    #if defined(USE_PEXT)
sf_always_inline void prefetch_next_tile(const i8* data) {
    if constexpr (Dimensions / Tiling::TileHeight > 2)
        for (IndexType k = 0; k < Tiling::TileHeight; k += CacheLineSize)
            prefetch(data + Tiling::TileHeight + k);
}
    #else
[[maybe_unused]] void prefetch_next_tile(const i8*) {}
    #endif

template<int sign>
sf_always_inline Tile apply_feature_single([[maybe_unused]] IndexType j, Tile acc, const i8* data) {
    static_assert(sign == +1 || sign == -1);
    [[maybe_unused]] auto* column = reinterpret_cast<const vec_i8_t*>(data);
    #ifdef USE_NEON
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; k += 2)
    {
        if constexpr (sign == +1)
        {
            acc[k]     = vaddw_s8(acc[k], vget_low_s8(column[k / 2]));
            acc[k + 1] = vaddw_high_s8(acc[k + 1], column[k / 2]);
        }
        else
        {
            acc[k]     = vsubw_s8(acc[k], vget_low_s8(column[k / 2]));
            acc[k + 1] = vsubw_high_s8(acc[k + 1], column[k / 2]);
        }
    }
    #elif defined(USE_LSX) && !defined(USE_LASX)
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; k += 2)
    {
        if constexpr (sign == +1)
        {
            const __m128i weight = __lsx_vld(reinterpret_cast<const void*>(&column[k]), 0);
            acc[k]               = vec_add_16(acc[k], __lsx_vsllwil_h_b(weight, 0));
            acc[k + 1]           = vec_add_16(acc[k + 1], __lsx_vexth_h_b(weight));
        }
        else
        {
            const __m128i weight = __lsx_vld(reinterpret_cast<const void*>(&column[k]), 0);
            acc[k]               = vec_sub_16(acc[k], __lsx_vsllwil_h_b(weight, 0));
            acc[k + 1]           = vec_sub_16(acc[k + 1], __lsx_vexth_h_b(weight));
        }
    }
    #elif defined(USE_PAIRED_WIDENING_ADD) \
      || (defined(USE_SSE2) && !defined(__wasm__) && !defined(__VSX__))
    static_assert(Tiling::NumRegs % 2 == 0);
    prefetch_next_tile(data);
    const vec_t zero = vec_zero();
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; k += 2)
    {
        const vec_t weight = vec_load(reinterpret_cast<const vec_t*>(data) + k / 2);
        #if defined(USE_PAIRED_WIDENING_ADD)
        const vec_t lo = vec_srai_16(vec_unpacklo_8(zero, weight), 8);
        const vec_t hi = vec_srai_16(vec_unpackhi_8(zero, weight), 8);
        #else
        // Plain SSE2: one compare gives the sign bytes for both halves
        const vec_t signs = _mm_cmpgt_epi8(zero, weight);
        const vec_t lo    = vec_unpacklo_8(weight, signs);
        const vec_t hi    = vec_unpackhi_8(weight, signs);
        #endif
        if constexpr (sign == +1)
        {
            acc[k]     = vec_add_16(acc[k], lo);
            acc[k + 1] = vec_add_16(acc[k + 1], hi);
        }
        else
        {
            acc[k]     = vec_sub_16(acc[k], lo);
            acc[k + 1] = vec_sub_16(acc[k + 1], hi);
        }
    }
    #else
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; ++k)
        if constexpr (sign == +1)
            acc[k] = vec_add_16(acc[k], vec_convert_8_16(column[k]));
        else
            acc[k] = vec_sub_16(acc[k], vec_convert_8_16(column[k]));
    #endif
    return acc;
}

    #if defined(USE_PAIRED_WIDENING_ADD)

template<int sign>
sf_always_inline Tile apply_feature_pair(Tile acc, const i8* data0, const i8* data1) {
    static_assert(sign == +1 || sign == -1);
    static_assert(Tiling::NumRegs % 2 == 0);
    prefetch_next_tile(data0);
    prefetch_next_tile(data1);
    const vec_t ones = vec_set_8(1);
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; k += 2)
    {
        const vec_t w0 = vec_load(reinterpret_cast<const vec_t*>(data0) + k / 2);
        const vec_t w1 = vec_load(reinterpret_cast<const vec_t*>(data1) + k / 2);
        const vec_t lo = vec_maddubs_16(ones, vec_unpacklo_8(w0, w1));
        const vec_t hi = vec_maddubs_16(ones, vec_unpackhi_8(w0, w1));
        if constexpr (sign == +1)
        {
            acc[k]     = vec_add_16(acc[k], lo);
            acc[k + 1] = vec_add_16(acc[k + 1], hi);
        }
        else
        {
            acc[k]     = vec_sub_16(acc[k], lo);
            acc[k + 1] = vec_sub_16(acc[k + 1], hi);
        }
    }
    return acc;
}

// acc += add - sub in one maddubs per half. Bias both rows to u8 so maddubs' unsigned
// operand is valid; the bias cancels and |add - sub| <= 255 can't saturate.
sf_always_inline Tile apply_feature_diff(Tile acc, const i8* add, const i8* sub) {
    static_assert(Tiling::NumRegs % 2 == 0);
    prefetch_next_tile(add);
    prefetch_next_tile(sub);
    const vec_t bias  = vec_set_8(-128);
    const vec_t signs = vec_set_16(-255);  // i8 pairs (+1, -1)
        #if defined(__clang__)
            #pragma clang loop unroll(full)
        #elif defined(__GNUC__)
            #pragma GCC unroll(Tiling::NumRegs / 2)
        #endif
    for (IndexType k = 0; k < Tiling::NumRegs; k += 2)
    {
        const vec_t ua = vec_xor(vec_load(reinterpret_cast<const vec_t*>(add) + k / 2), bias);
        const vec_t us = vec_xor(vec_load(reinterpret_cast<const vec_t*>(sub) + k / 2), bias);
        acc[k]         = vec_add_16(acc[k], vec_maddubs_16(vec_unpacklo_8(ua, us), signs));
        acc[k + 1]     = vec_add_16(acc[k + 1], vec_maddubs_16(vec_unpackhi_8(ua, us), signs));
    }
    return acc;
}

    #endif

#endif

// The weight-table base already includes the tile offset.
template<int sign>
sf_always_inline Tile
apply_features(IndexType j, Tile acc, const u16* indices, int count, const i8* weights) {
    static_assert(sign == +1 || sign == -1);
    int i = 0;
#if defined(USE_PAIRED_WIDENING_ADD)
    for (; i + 1 < count; i += 2)
        acc = apply_feature_pair<sign>(acc, &weights[usize(indices[i]) * Dimensions],
                                       &weights[usize(indices[i + 1]) * Dimensions]);
#endif
    for (; i < count; ++i)
        acc = apply_feature_single<sign>(j, acc, &weights[usize(indices[i]) * Dimensions]);
    return acc;
}

// Applies one sign's psq and threat/pp rows. With paired widening, an odd row is held back
// in `odd` so it can be combined with the other sign's odd row.
template<int sign, typename PsqRows>
sf_always_inline Tile apply_features_but_odd(IndexType                 j,
                                             Tile                      acc,
                                             const PsqRows&            psq,
                                             const u16*                thr,
                                             int                       thrCount,
                                             const FeatureTransformer& ft,
                                             const WeightType*         psqBase,
                                             const i8*&                odd) {
    const auto* thrWeights = &ft.threatAndPpWeights[j];
    const int   psqCount   = int(psq.size());
    const auto  psqRow     = [&](int i) {
        if constexpr (std::is_same_v<PsqRows, PSQFeatureSet::IndexList>)
            return &psqBase[usize(psq[i]) * Dimensions + j];
        else
            return psq[i] + j;
    };
    odd   = nullptr;
    int i = 0;
#if defined(USE_PAIRED_WIDENING_ADD)
    for (; i + 1 < psqCount; i += 2)
        acc = apply_feature_pair<sign>(acc, psqRow(i), psqRow(i + 1));

    // Pair the odd psq row with the first threat/pp row of the same sign, if any.
    if (i < psqCount)
    {
        if (thrCount == 0)
        {
            odd = psqRow(i);
            return acc;
        }
        acc = apply_feature_pair<sign>(acc, psqRow(i), &thrWeights[usize(thr[0]) * Dimensions]);
        ++thr;
        --thrCount;
    }

    if (thrCount % 2 != 0)
        odd = &thrWeights[usize(thr[--thrCount]) * Dimensions];
#else
    for (; i < psqCount; ++i)
        acc = apply_feature_single<sign>(j, acc, psqRow(i));
#endif
    return apply_features<sign>(j, acc, thr, thrCount, thrWeights);
}

sf_always_inline Tile apply_odd_features(IndexType j,
                                         Tile      acc,
                                         const i8* removed,
                                         const i8* added) {
#if defined(USE_PAIRED_WIDENING_ADD)
    if (removed && added)
        return apply_feature_diff(acc, added, removed);
#endif
    if (removed)
        acc = apply_feature_single<-1>(j, acc, removed);
    if (added)
        acc = apply_feature_single<+1>(j, acc, added);
    return acc;
}

sf_always_inline Tile apply_psq_features(IndexType                       j,
                                         Tile                            acc,
                                         const PSQFeatureSet::IndexList& removed,
                                         const PSQFeatureSet::IndexList& added,
                                         const FeatureTransformer&       ft,
                                         const WeightType*               psqWeights) {
    const i8 *oddRemoved, *oddAdded;
    acc = apply_features_but_odd<-1>(j, acc, removed, nullptr, 0, ft, psqWeights, oddRemoved);
    acc = apply_features_but_odd<+1>(j, acc, added, nullptr, 0, ft, psqWeights, oddAdded);
    return apply_odd_features(j, acc, oddRemoved, oddAdded);
}

template<typename PsqRemoved, typename PsqAdded>
sf_always_inline Tile apply_combined_features(IndexType                          j,
                                              Tile                               acc,
                                              const PsqRemoved&                  psqRemoved,
                                              const ThreatFeatureSet::IndexList& thrRemoved,
                                              const PsqAdded&                    psqAdded,
                                              const ThreatFeatureSet::IndexList& thrAdded,
                                              const FeatureTransformer&          ft,
                                              const WeightType*                  psqBase) {
    const i8 *oddRemoved, *oddAdded;
    acc = apply_features_but_odd<-1>(j, acc, psqRemoved, thrRemoved.begin(), thrRemoved.ssize(), ft,
                                     psqBase, oddRemoved);
    acc = apply_features_but_odd<+1>(j, acc, psqAdded, thrAdded.begin(), thrAdded.ssize(), ft,
                                     psqBase, oddAdded);
    return apply_odd_features(j, acc, oddRemoved, oddAdded);
}

template<typename Removed, typename Added>
sf_always_inline void apply_combined(Color                              perspective,
                                     const FeatureTransformer&          featureTransformer,
                                     const AccumulatorState&            from,
                                     AccumulatorState&                  to,
                                     const Added&                       added,
                                     const Removed&                     removed,
                                     const ThreatFeatureSet::IndexList& thrAdded,
                                     const ThreatFeatureSet::IndexList& thrRemoved) {

    const auto& fromAcc = from.accumulation[perspective];
    auto&       toAcc   = to.accumulation[perspective];

    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        Tile acc = load_tile(j, fromAcc.data());

        acc = apply_combined_features(j, acc, removed, thrRemoved, added, thrAdded,
                                      featureTransformer, nullptr);

        store_tile(j, toAcc.data(), acc);
    }
}

template<int RemovedCount, int AddedCount>
void apply_combined_fixed(Color                              perspective,
                          const FeatureTransformer&          featureTransformer,
                          const AccumulatorState&            from,
                          AccumulatorState&                  to,
                          const RowList&                     added,
                          const RowList&                     removed,
                          const ThreatFeatureSet::IndexList& thrAdded,
                          const ThreatFeatureSet::IndexList& thrRemoved) {
    std::array<const i8*, RemovedCount> removedRows;
    std::array<const i8*, AddedCount>   addedRows;
    std::copy_n(removed.begin(), RemovedCount, removedRows.begin());
    std::copy_n(added.begin(), AddedCount, addedRows.begin());

    apply_combined(perspective, featureTransformer, from, to, addedRows, removedRows, thrAdded,
                   thrRemoved);
}

void apply_combined_dispatch(Color                              perspective,
                             const FeatureTransformer&          ft,
                             const AccumulatorState&            from,
                             AccumulatorState&                  to,
                             const RowList&                     added,
                             const RowList&                     removed,
                             const ThreatFeatureSet::IndexList& thrAdded,
                             const ThreatFeatureSet::IndexList& thrRemoved) {
    // Dispatch once; feature counts and row addresses stay fixed across tiles.
    if (removed.size() == 1 && added.size() == 1)
        apply_combined_fixed<1, 1>(perspective, ft, from, to, added, removed, thrAdded, thrRemoved);
    else if (removed.size() == 2 && added.size() == 1)
        apply_combined_fixed<2, 1>(perspective, ft, from, to, added, removed, thrAdded, thrRemoved);
    else if (removed.size() == 1 && added.size() == 2)
        apply_combined_fixed<1, 2>(perspective, ft, from, to, added, removed, thrAdded, thrRemoved);
    else if (removed.size() == 2 && added.size() == 2)
        apply_combined_fixed<2, 2>(perspective, ft, from, to, added, removed, thrAdded, thrRemoved);
    else
        apply_combined(perspective, ft, from, to, added, removed, thrAdded, thrRemoved);
}

// Collects the piece-square and king features changed by a move
sf_always_inline void append_changed_rows(Color                       perspective,
                                          const FeatureTransformer&   featureTransformer,
                                          const Features::BoardState& before,
                                          const Features::BoardState& after,
                                          const DirtyPiece&           dirtyPiece,
                                          RowList&                    removed,
                                          RowList&                    added) {
    const Square ksq = lsb(after.pieces(perspective, KING));
    const auto*  psqWeights =
      featureTransformer.psq_weights(PSQFeatureSet::king_bucket(perspective, ksq));

    PSQFeatureSet::IndexList psqRemoved, psqAdded;
    PSQFeatureSet::append_changed_indices(perspective, ksq, before, after, dirtyPiece, psqRemoved,
                                          psqAdded);
    append_rows(removed, psqRemoved, psqWeights);
    append_rows(added, psqAdded, psqWeights);

    if (!KingFeatureSet::is_affected_by(dirtyPiece))
        return;

    KingFeatureSet::IndexList kingRemoved, kingAdded;
    KingFeatureSet::append_changed_indices(perspective, before, after, dirtyPiece, kingRemoved,
                                           kingAdded);
    append_rows(removed, kingRemoved, featureTransformer.kingWeights.data());
    append_rows(added, kingAdded, featureTransformer.kingWeights.data());
}

template<bool Forward>
void update_accumulator_incremental(Color                       perspective,
                                    const FeatureTransformer&   featureTransformer,
                                    const Features::BoardState& before,
                                    const Features::BoardState& after,
                                    AccumulatorState&           target_state,
                                    const AccumulatorState&     computed) {

    assert(computed.computed[perspective]);
    assert(!target_state.computed[perspective]);

    // The size must be enough to contain the largest possible update.
    // That might depend on the feature set and generally relies on the
    // feature set's update cost calculation to be correct and never allow
    // updates with more added/removed features than MaxActiveDimensions.
    RowList                     rowsRemoved, rowsAdded;
    ThreatFeatureSet::IndexList thrRemoved, thrAdded;

    // The board states are those before and after the move, no matter the direction
    const auto& move = Forward ? target_state : computed;
    const auto  ksq  = lsb(after.pieces(perspective, KING));

    // Used solely for prefetching
    const auto* threatPpBase = &featureTransformer.threatAndPpWeights[0];
    IndexType   pfStride     = FeatureTransformer::OutputDimensions;

    auto& oldRows = Forward ? rowsRemoved : rowsAdded;
    auto& newRows = Forward ? rowsAdded : rowsRemoved;
    auto& oldThr  = Forward ? thrRemoved : thrAdded;
    auto& newThr  = Forward ? thrAdded : thrRemoved;

    ThreatFeatureSet::append_changed_indices(perspective, ksq, move.dirtyThreats, oldThr, newThr,
                                             threatPpBase, pfStride);
    PairFeatureSet::append_changed_indices(perspective, ksq, move.dirtyPawnPairs, oldThr, newThr,
                                           threatPpBase, pfStride);
    append_changed_rows(perspective, featureTransformer, before, after, move.dirtyPiece, oldRows,
                        newRows);

    apply_combined_dispatch(perspective, featureTransformer, computed, target_state, rowsAdded,
                            rowsRemoved, thrAdded, thrRemoved);

    target_state.computed[perspective] = true;
}

void update_accumulator_incremental_both(const FeatureTransformer&   featureTransformer,
                                         const Features::BoardState& before,
                                         const Features::BoardState& after,
                                         AccumulatorState&           target_state,
                                         const AccumulatorState&     computed) {

    assert(computed.computed[WHITE]);
    assert(computed.computed[BLACK]);
    assert(!target_state.computed[WHITE]);
    assert(!target_state.computed[BLACK]);

    const Square white_ksq = lsb(after.pieces(WHITE, KING));
    const Square black_ksq = lsb(after.pieces(BLACK, KING));

    RowList                     rows_removed[COLOR_NB], rows_added[COLOR_NB];
    ThreatFeatureSet::IndexList thr_removed[COLOR_NB], thr_added[COLOR_NB];

    const auto* threat_pp_base = &featureTransformer.threatAndPpWeights[0];
    const auto  pf_stride      = FeatureTransformer::OutputDimensions;

    ThreatFeatureSet::append_changed_indices_both(
      white_ksq, black_ksq, target_state.dirtyThreats, thr_removed[WHITE], thr_added[WHITE],
      thr_removed[BLACK], thr_added[BLACK], threat_pp_base, pf_stride);
    PairFeatureSet::append_changed_indices_both(
      white_ksq, black_ksq, target_state.dirtyPawnPairs, thr_removed[WHITE], thr_added[WHITE],
      thr_removed[BLACK], thr_added[BLACK], threat_pp_base, pf_stride);

    for (Color c : {WHITE, BLACK})
        append_changed_rows(c, featureTransformer, before, after, target_state.dirtyPiece,
                            rows_removed[c], rows_added[c]);

    for (Color c : {WHITE, BLACK})
    {
        apply_combined_dispatch(c, featureTransformer, computed, target_state, rows_added[c],
                                rows_removed[c], thr_added[c], thr_removed[c]);
        target_state.computed[c] = true;
    }
}

Bitboard get_changed_pieces(const std::array<Piece, SQUARE_NB>& oldPieces,
                            const std::array<Piece, SQUARE_NB>& newPieces) {
#if defined(USE_AVX2)
    static_assert(sizeof(Piece) == 1);
    Bitboard sameBB = 0;

    for (int i = 0; i < 64; i += 32)
    {
        const __m256i old_v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&oldPieces[i]));
        const __m256i new_v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&newPieces[i]));
        const __m256i cmpEqual  = _mm256_cmpeq_epi8(old_v, new_v);
        const u32     equalMask = _mm256_movemask_epi8(cmpEqual);
        sameBB |= static_cast<Bitboard>(equalMask) << i;
    }
    return ~sameBB;
#elif defined(USE_LASX)
    static_assert(sizeof(Piece) == 1);

    Bitboard changed = 0;

    for (int i = 0; i < 64; i += 32)
    {
        const __m256i old_v = __lasx_xvld(reinterpret_cast<const void*>(&oldPieces[i]), 0);
        const __m256i new_v = __lasx_xvld(reinterpret_cast<const void*>(&newPieces[i]), 0);
        const __m256i diff  = __lasx_xvxor_v(old_v, new_v);
        const __m256i mask  = __lasx_xvmsknz_b(diff);
        const auto    lo    = __lasx_xvpickve2gr_d(mask, 0);
        const auto    hi    = __lasx_xvpickve2gr_d(mask, 2);

        changed |= (static_cast<Bitboard>(lo) | (static_cast<Bitboard>(hi) << 16)) << i;
    }

    return changed;
#elif defined(USE_LSX)
    static_assert(sizeof(Piece) == 1);

    Bitboard changed = 0;

    for (int i = 0; i < 64; i += 16)
    {
        const __m128i old_v = __lsx_vld(reinterpret_cast<const void*>(&oldPieces[i]), 0);
        const __m128i new_v = __lsx_vld(reinterpret_cast<const void*>(&newPieces[i]), 0);
        const __m128i diff  = __lsx_vxor_v(old_v, new_v);
        const __m128i mask  = __lsx_vmsknz_b(diff);

        changed |= static_cast<Bitboard>(__lsx_vpickve2gr_d(mask, 0)) << i;
    }

    return changed;
#elif defined(USE_NEON)
    uint8x16x4_t old_v = vld4q_u8(reinterpret_cast<const u8*>(oldPieces.data()));
    uint8x16x4_t new_v = vld4q_u8(reinterpret_cast<const u8*>(newPieces.data()));
    auto         cmp   = [=](const int i) { return vceqq_u8(old_v.val[i], new_v.val[i]); };

    uint8x16_t cmp0_1 = vsriq_n_u8(cmp(1), cmp(0), 1);
    uint8x16_t cmp2_3 = vsriq_n_u8(cmp(3), cmp(2), 1);
    uint8x16_t merged = vsriq_n_u8(cmp2_3, cmp0_1, 2);
    merged            = vsriq_n_u8(merged, merged, 4);
    uint8x8_t sameBB  = vshrn_n_u16(vreinterpretq_u16_u8(merged), 4);

    return ~vget_lane_u64(vreinterpret_u64_u8(sameBB), 0);
#elif defined(USE_SSE2)
    Bitboard sameBB = 0;

    for (int i = 0; i < 64; i += 16)
    {
        const __m128i old_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&oldPieces[i]));
        const __m128i new_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&newPieces[i]));
        const __m128i same  = _mm_cmpeq_epi8(old_v, new_v);

        sameBB |= static_cast<Bitboard>(_mm_movemask_epi8(same)) << i;
    }

    return ~sameBB;
#elif defined(USE_RVV)

    #define IMPL(mx, bx) \
        return __riscv_vmv_x_s_u64m1_u64(__riscv_vreinterpret_v_u8m1_u64m1( \
          __riscv_vreinterpret_v_b##bx##_u8m1(__riscv_vmsne_vv_i8m##mx##_b##bx( \
            __riscv_vle8_v_i8m##mx(reinterpret_cast<const i8*>(oldPieces.data()), 64), \
            __riscv_vle8_v_i8m##mx(reinterpret_cast<const i8*>(newPieces.data()), 64), 64))))


    usize vl = __riscv_vsetvlmax_e8m1();
    if (vl >= 64)
        IMPL(1, 8);
    else if (vl == 32)
        IMPL(2, 4);
    else
        IMPL(4, 2);

    #undef IMPL

#else
    Bitboard changed = 0;

    for (Square sq = SQUARE_ZERO; sq < SQUARE_NB; ++sq)
        changed |= static_cast<Bitboard>(oldPieces[sq] != newPieces[sq]) << sq;

    return changed;
#endif
}

// Brings a cache entry up to date for the given position, except for its accumulation.
// Returns the piece-square features to change there.
void update_cache_entry(Color                               perspective,
                        Square                              ksq,
                        AccumulatorCaches::Entry&           entry,
                        const std::array<Piece, SQUARE_NB>& pieces,
                        Bitboard                            pieceBB,
                        int                                 pieceState,
                        PSQFeatureSet::IndexList&           removed,
                        PSQFeatureSet::IndexList&           added) {
    PSQFeatureSet::append_diff_indices(perspective, ksq, entry.pieces, entry.pieceBB,
                                       entry.pieceState, pieces, pieceBB, pieceState,
                                       get_changed_pieces(entry.pieces, pieces), removed, added);
    entry.pieces     = pieces;
    entry.pieceBB    = pieceBB;
    entry.pieceState = pieceState;
}

void undo_dirty_piece(const DirtyPiece&             dirtyPiece,
                      std::array<Piece, SQUARE_NB>& pieces,
                      Bitboard&                     pieceBB) {
    if (dirtyPiece.to != SQ_NONE)
    {
        pieces[dirtyPiece.to] = NO_PIECE;
        pieceBB &= ~square_bb(dirtyPiece.to);
    }

    if (dirtyPiece.add_sq != SQ_NONE)
    {
        pieces[dirtyPiece.add_sq] = NO_PIECE;
        pieceBB &= ~square_bb(dirtyPiece.add_sq);
    }

    if (dirtyPiece.remove_sq != SQ_NONE)
    {
        pieces[dirtyPiece.remove_sq] = dirtyPiece.remove_pc;
        pieceBB |= square_bb(dirtyPiece.remove_sq);
    }

    pieces[dirtyPiece.from] = dirtyPiece.pc;
    pieceBB |= square_bb(dirtyPiece.from);
}

// Piece-square data comes from the Finny table entry, while the threats and
// king features are built from the active features
void update_accumulator_refresh_cache(Color                       perspective,
                                      const FeatureTransformer&   featureTransformer,
                                      const Position&             pos,
                                      const Features::BoardState& board,
                                      AccumulatorState&           accumulator,
                                      AccumulatorCaches&          cache) {

    const Square ksq   = pos.square<KING>(perspective);
    auto&        entry = cache[PSQFeatureSet::cache_bucket(board, perspective)][perspective];
    const auto*  psqWeights =
      featureTransformer.psq_weights(PSQFeatureSet::king_bucket(perspective, ksq));
    PSQFeatureSet::IndexList removed, added;

    update_cache_entry(perspective, ksq, entry, pos.piece_array(), pos.pieces(),
                       PSQFeatureSet::piece_state(board, perspective), removed, added);

    ThreatFeatureSet::IndexList active;
    ThreatFeatureSet::append_active_indices(perspective, pos, active);
    PairFeatureSet::append_active_indices(perspective, pos, active);

    KingFeatureSet::IndexList kingActive;
    RowList                   kingRows;
    KingFeatureSet::append_active_indices(perspective, board, kingActive);
    append_rows(kingRows, kingActive, featureTransformer.kingWeights.data());

    accumulator.computed[perspective] = true;

    static const RowList                     noRows{};
    static const ThreatFeatureSet::IndexList noThreats{};

    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        Tile acc = load_tile(j, entry.accumulation.data());

        acc = apply_psq_features(j, acc, removed, added, featureTransformer, psqWeights);

        store_tile(j, &entry.accumulation[0], acc);

        acc = apply_combined_features(j, acc, noRows, noThreats, kingRows, active,
                                      featureTransformer, nullptr);

        store_tile(j, accumulator.accumulation[perspective].data(), acc);
    }
}

}

// Updates accumulator for a change of the cache bucket, and also updates the
// accumulator cache for the old and new bucket.
bool AccumulatorStack::try_hybrid_update(Color                     perspective,
                                         const Position&           pos,
                                         const FeatureTransformer& featureTransformer,
                                         AccumulatorCaches&        cache,
                                         usize                     idx) noexcept {

    constexpr int MIN_PC_COUNT_HYBRID = 15;

    if (idx == 0 || pos.count<ALL_PIECES>() < MIN_PC_COUNT_HYBRID)
        return false;

    auto&       target     = accumulators[idx];
    const auto& dirtyPiece = target.dirtyPiece;
    const auto& before     = target.before;
    const auto& after      = accumulators[idx + 1].before;

    const Square oldKsq    = lsb(before.pieces(perspective, KING));
    const Square ksq       = lsb(after.pieces(perspective, KING));
    const int    oldBucket = PSQFeatureSet::cache_bucket(before, perspective);
    const int    newBucket = PSQFeatureSet::cache_bucket(after, perspective);

    if (((int(oldKsq) ^ int(ksq)) & FILE_E) || oldBucket == newBucket)
        return false;

    if (!accumulators[idx - 1].computed[perspective])
    {
        const usize begin = find_last_usable_accumulator(perspective, idx - 1);

        if (!accumulators[begin].computed[perspective])
            return false;

        forward_update_incremental(perspective, featureTransformer, begin, idx);
    }

    auto     pieces  = pos.piece_array();
    Bitboard pieceBB = pos.pieces();

    for (usize i = size - 1; i > idx; --i)
        undo_dirty_piece(accumulators[i].dirtyPiece, pieces, pieceBB);

    assert(accumulators[idx - 1].computed[perspective]);
    assert(!target.computed[perspective]);

    auto     previousPieces  = pieces;  // copies 64 bytes!
    Bitboard previousPieceBB = pieceBB;
    undo_dirty_piece(dirtyPiece, previousPieces, previousPieceBB);

    auto&       oldEntry = cache[oldBucket][perspective];
    auto&       newEntry = cache[newBucket][perspective];
    const auto* oldPsqWeights =
      featureTransformer.psq_weights(PSQFeatureSet::king_bucket(perspective, oldKsq));
    const auto* psqWeights =
      featureTransformer.psq_weights(PSQFeatureSet::king_bucket(perspective, ksq));

    // "Remove" means we need to remove them from the cache entry,
    // "Add" means add them to the entry to get the accumulator we want
    PSQFeatureSet::IndexList oldRemove, oldAdd, newRemove, newAdd;

    update_cache_entry(perspective, oldKsq, oldEntry, previousPieces, previousPieceBB,
                       PSQFeatureSet::piece_state(before, perspective), oldRemove, oldAdd);
    update_cache_entry(perspective, ksq, newEntry, pieces, pieceBB,
                       PSQFeatureSet::piece_state(after, perspective), newRemove, newAdd);

    if (oldRemove.size() + oldAdd.size() > 0)
    {
        for (IndexType j = 0; j < Dimensions; increment_index(j))
        {
            Tile acc = load_tile(j, oldEntry.accumulation.data());

            acc = apply_psq_features(j, acc, oldRemove, oldAdd, featureTransformer, oldPsqWeights);

            store_tile(j, oldEntry.accumulation.data(), acc);
        }
    }

    ThreatFeatureSet::IndexList thrRemoved, thrAdded;  // also contain pp indices
    const auto*                 threatPpBase = &featureTransformer.threatAndPpWeights[0];
    IndexType                   pfStride     = FeatureTransformer::OutputDimensions;
    ThreatFeatureSet::append_changed_indices(perspective, ksq, target.dirtyThreats, thrRemoved,
                                             thrAdded, threatPpBase, pfStride);
    PairFeatureSet::append_changed_indices(perspective, ksq, target.dirtyPawnPairs, thrRemoved,
                                           thrAdded, threatPpBase, pfStride);

    KingFeatureSet::IndexList kingRemoved, kingAdded;
    RowList                   kingRowsRemoved, kingRowsAdded;
    KingFeatureSet::append_changed_indices(perspective, before, after, dirtyPiece, kingRemoved,
                                           kingAdded);
    append_rows(kingRowsRemoved, kingRemoved, featureTransformer.kingWeights.data());
    append_rows(kingRowsAdded, kingAdded, featureTransformer.kingWeights.data());

    const auto& fromAcc = accumulators[idx - 1].accumulation[perspective];
    auto&       toAcc   = target.accumulation[perspective];

    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        Tile acc = load_tile(j, newEntry.accumulation.data());

        acc = apply_psq_features(j, acc, newRemove, newAdd, featureTransformer, psqWeights);

        store_tile(j, newEntry.accumulation.data(), acc);

        // adding the old accumulator adds (most of) the threats, pp and king weights that we need
        acc = apply<+1>(j, acc, &fromAcc[j]);
        // But we have added a whole bunch of psq weights for the wrong bucket which we
        // need to remove by removing the cached psq accumulation for the old bucket
        acc = apply<-1>(j, acc, &oldEntry.accumulation[j]);

        acc = apply_combined_features(j, acc, kingRowsRemoved, thrRemoved, kingRowsAdded, thrAdded,
                                      featureTransformer, nullptr);

        store_tile(j, toAcc.data(), acc);
    }

    target.computed[perspective] = true;

    return true;
}

}
