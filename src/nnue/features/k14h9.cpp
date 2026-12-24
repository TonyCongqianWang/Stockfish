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


//Definition of input features K14H9 of NNUE evaluation function

#include "k14h9.h"

#include <array>

#include "../../bitboard.h"
#include "../../misc.h"
#include "../../position.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish::Eval::NNUE::Features {

namespace {

struct KingInfo {
    u16 offset;    // first feature of the bucket, in multiples of the board size
    u8  key;       // king bucket and mirroring
    u8  inBucket;  // number of the square in its bucket
    u32 orient;
};

// By perspective and king square
constexpr auto KingInfos = [] {
    std::array<std::array<KingInfo, SQUARE_NB>, COLOR_NB> table{};

    int offset = 0;
    for (int b = 0; b < K14H9::KingBucketNb; ++b)
    {
        int n = 0;
        for (int s = 0; s < SQUARE_NB; ++s)
            if (K14H9::KingBuckets[s] == b && (s & 7) >= FILE_E)
            {
                for (int c = 0; c < COLOR_NB; ++c)
                {
                    const int flip         = 56 * c;
                    table[c][s ^ flip]     = {u16(offset), u8(2 * b), u8(n), u32(flip)};
                    table[c][s ^ flip ^ 7] = {u16(offset), u8(2 * b + 1), u8(n), u32(flip ^ 7)};
                }
                ++n;
            }
        offset += int(K14H9::PieceDimensions + n * K14H9::KingDimensions) / SQUARE_NB;
    }
    return table;
}();

constexpr int minor_state(int us, int them, bool noPawnsUs, bool noPawnsThem) {
    if (us == 2)
        return them;
    if (them == 2)
        return 3 + us;
    if (us == them)
        return (us ? 9 : 5) + 2 * noPawnsUs + noPawnsThem;
    return us ? 13 + noPawnsUs : 15 + noPawnsThem;
}

// Our rook. States without one are never used, they are mapped to 0.
constexpr int rook_state(int us, int them, bool noPawnsUs, bool noPawnsThem) {
    if (us == 0)
        return 0;
    if (us == 2)
        return them;
    if (them == 2)
        return 3;
    return them ? 4 + 2 * noPawnsUs + noPawnsThem : 8 + noPawnsUs;
}

using OffsetRow = std::array<u16, PIECE_NB>;

// Offset of the feature block of each piece within a king bucket. These are multiples of 64, so
// the orientation can be folded into them:
// (s ^ orient) + offset == s ^ (offset + orient)
alignas(64) constexpr auto Offsets = [] {
    std::array<std::array<std::array<OffsetRow, K14H9::MaxBucketSize>, K14H9::MaterialNb>, COLOR_NB>
      table{};
    for (int c = 0; c < COLOR_NB; ++c)
        for (int material = 0; material < K14H9::MaterialNb; ++material)
            for (int k = 0; k < K14H9::MaxBucketSize; ++k)
            {
                const int  ours   = c == WHITE ? material / 6 : material % 6;
                const int  theirs = c == WHITE ? material % 6 : material / 6;
                const int  us = ours / 2, them = theirs / 2;
                const bool npUs = ours % 2, npThem = theirs % 2;

                auto&      row    = table[c][material][k];
                int        base   = 0;
                const auto append = [&](int pc, int state, int stateNb) {
                    row[pc ^ (8 * c)] = u16((base + state) * SQUARE_NB);
                    base += stateNb;
                };

                for (Piece pc : {W_KNIGHT, B_KNIGHT, W_BISHOP, B_BISHOP})
                    append(pc, minor_state(us, them, npUs, npThem), K14H9::MinorStateNb);
                append(W_ROOK, rook_state(us, them, npUs, npThem), K14H9::RookStateNb);
                append(B_ROOK, rook_state(them, us, npThem, npUs), K14H9::RookStateNb);
                append(W_QUEEN, them, K14H9::QueenStateNb);
                append(B_QUEEN, us, K14H9::QueenStateNb);
                for (Piece pc : {W_PAWN, B_PAWN})
                    append(pc, 2 * (us > 0) + (them > 0), K14H9::PawnStateNb);

                append(B_KING, k * K14H9::HeavyStateNb + 3 * us + them, 0);
            }
    return table;
}();

// Heavy state of both sides by material
constexpr auto HeavyStates = [] {
    std::array<u8, K14H9::MaterialNb> table{};
    for (int m = 0; m < K14H9::MaterialNb; ++m)
        table[m] = u8(3 * (m / 6 / 2) + m % 6 / 2);
    return table;
}();

sf_always_inline const OffsetRow&
offset_row(Color perspective, int material, const KingInfo& king) {
    return Offsets[perspective][material][king.inBucket];
}

sf_always_inline u16 index(const OffsetRow& row, u32 orient, Square s, Piece pc) {
    return u16(u32(s) ^ (row[pc] + orient));
}

}

K14H9::State K14H9::state(const Position& pos) {
    // Branchless, as this is hard to predict
    const auto side = [&](Color c) {
        const int queen = pos.count<QUEEN>(c) != 0, rook = pos.count<ROOK>(c) != 0;
        return 2 * (2 * queen + (rook & ~queen)) + (pos.count<PAWN>(c) == 0);
    };
    return {{pos.square<KING>(WHITE), pos.square<KING>(BLACK)}, u8(6 * side(WHITE) + side(BLACK))};
}

bool K14H9::same_group(const State& a, const State& b, Color perspective) {
    const auto& infos = KingInfos[perspective];
    return a.material == b.material
        && infos[a.ksq[perspective]].key == infos[b.ksq[perspective]].key;
}

int K14H9::cache_bucket(const State& st, Color perspective) {
    return KingInfos[perspective][st.ksq[perspective]].key * HeavyStateNb
         + HeavyStates[st.material];
}

IndexType K14H9::bucket_offset(Color perspective, Square ksq) {
    return IndexType(KingInfos[perspective][ksq].offset) * SQUARE_NB;
}

#if defined(USE_AVX512ICL)
void K14H9::write_indices(const std::array<Piece, SQUARE_NB>& pieces,
                          Bitboard                            bb,
                          Color                               perspective,
                          const State&                        st,
                          IndexList&                          out) {
    auto* write = out.make_space(popcount(bb));

    const auto& king = KingInfos[perspective][st.ksq[perspective]];
    const auto& row  = offset_row(perspective, st.material, king);

    const __m512i offsets = _mm512_add_epi16(
      _mm512_castsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i*>(row.data()))),
      _mm512_set1_epi16(i16(king.orient)));

    const __m512i squares =
      _mm512_cvtepi8_epi16(_mm512_castsi512_si256(_mm512_maskz_compress_epi8(bb, AllSquares)));
    const __m512i pcs = _mm512_cvtepi8_epi16(
      _mm512_castsi512_si256(_mm512_maskz_compress_epi8(bb, _mm512_loadu_si512(pieces.data()))));

    _mm512_storeu_si512(write, _mm512_xor_si512(squares, _mm512_permutexvar_epi16(pcs, offsets)));
}
#else
void K14H9::write_indices(const std::array<Piece, SQUARE_NB>& pieces,
                          Bitboard                            bb,
                          Color                               perspective,
                          const State&                        st,
                          IndexList&                          out) {
    const auto& king = KingInfos[perspective][st.ksq[perspective]];
    const auto& row  = offset_row(perspective, st.material, king);
    while (bb)
    {
        const Square s = pop_lsb(bb);
        out.push_back(index(row, king.orient, s, pieces[s]));
    }
}
#endif

u16 K14H9::make_king_index(Color perspective, const State& st) {
    const auto& king = KingInfos[perspective][st.ksq[perspective]];
    return index(offset_row(perspective, st.material, king), king.orient, st.ksq[~perspective],
                 make_piece(~perspective, KING));
}

void K14H9::append_changed_indices(Color           perspective,
                                   const State&    before,
                                   const DiffType& diff,
                                   IndexList&      removed,
                                   IndexList&      added) {
    const auto& king   = KingInfos[perspective][before.ksq[perspective]];
    const auto& row    = offset_row(perspective, before.material, king);
    const u32   orient = king.orient;

    if (diff.pc == make_piece(perspective, KING))
    {
        const Square theirKsq  = before.ksq[~perspective];
        const Piece  theirKing = make_piece(~perspective, KING);
        const auto&  newKing   = KingInfos[perspective][diff.to];
        removed.push_back(index(row, orient, theirKsq, theirKing));
        added.push_back(
          index(offset_row(perspective, before.material, newKing), orient, theirKsq, theirKing));
    }
    else
    {
        removed.push_back(index(row, orient, diff.from, diff.pc));
        if (diff.to != SQ_NONE)
            added.push_back(index(row, orient, diff.to, diff.pc));
    }

    if (diff.remove_sq != SQ_NONE)
        removed.push_back(index(row, orient, diff.remove_sq, diff.remove_pc));

    if (diff.add_sq != SQ_NONE)
        added.push_back(index(row, orient, diff.add_sq, diff.add_pc));
}

}  // namespace Stockfish::Eval::NNUE::Features
