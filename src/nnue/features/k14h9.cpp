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
#include <cassert>

#include "../../bitboard.h"
#include "../../misc.h"
#include "../../position.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish::Eval::NNUE::Features {

namespace {

// Offset of a piece's feature block within a king bucket, by piece state and by piece
// relative to the perspective (white: own). To be added to the oriented square.
using OffsetTable = std::array<std::array<u16, PIECE_NB>, K14H9::PieceStateNb>;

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

alignas(64) constexpr OffsetTable Offsets = [] {
    OffsetTable table{};
    for (int state = 0; state < K14H9::PieceStateNb; ++state)
    {
        const int  us = state / 6 / 2, them = state % 6 / 2;
        const bool npUs = state / 6 % 2, npThem = state % 6 % 2;

        auto&     row  = table[state];
        IndexType base = 0;

        const int minor = minor_state(us, them, npUs, npThem);
        for (Piece pc : {W_KNIGHT, B_KNIGHT, W_BISHOP, B_BISHOP})
        {
            row[pc] = u16(base + minor * SQUARE_NB);
            base += K14H9::MinorStateNb * SQUARE_NB;
        }

        row[W_ROOK] = u16(base + rook_state(us, them, npUs, npThem) * SQUARE_NB);
        base += K14H9::RookStateNb * SQUARE_NB;
        row[B_ROOK] = u16(base + rook_state(them, us, npThem, npUs) * SQUARE_NB);
        base += K14H9::RookStateNb * SQUARE_NB;

        row[W_QUEEN] = u16(base + them * SQUARE_NB);
        base += K14H9::QueenStateNb * SQUARE_NB;
        row[B_QUEEN] = u16(base + us * SQUARE_NB);
        base += K14H9::QueenStateNb * SQUARE_NB;

        // Pawns are never on the first rank
        const int pawn = 2 * (us > 0) + (them > 0);
        for (Piece pc : {W_PAWN, B_PAWN})
        {
            row[pc] = u16(base + pawn * K14H9::PawnSquareNb - SQ_A2);
            base += K14H9::PawnStateNb * K14H9::PawnSquareNb;
        }
    }
    return table;
}();

sf_always_inline IndexType make_index(Color perspective, u8 orient, Square s, Piece pc, int state) {
    return IndexType(u8(s) ^ orient) + Offsets[state][int(pc) ^ (8 * perspective)];
}

sf_always_inline u8 orientation(Color perspective, Square ksq) {
    return u8(OrientTBL[ksq]) ^ u8(56 * perspective);
}

int side_heavy_state(const BoardState& bs, Color c) {
    // Branchless, as this is hard to predict
    const int queen = bool(bs.pieces(c, QUEEN));
    return 2 * queen + (bool(bs.pieces(c, ROOK)) & !queen);
}

int side_state(const BoardState& bs, Color c) {
    return 2 * side_heavy_state(bs, c) + !bs.pieces(c, PAWN);
}

#if defined(USE_AVX512ICL)
void write_indices(const std::array<Piece, SQUARE_NB>& pieces,
                   Bitboard                            bb,
                   Color                               perspective,
                   u8                                  orient,
                   int                                 state,
                   K14H9::IndexList&                   out) {
    auto* write = out.make_space(popcount(bb));

    const __m512i offsets = _mm512_castsi256_si512(
      _mm256_load_si256(reinterpret_cast<const __m256i*>(Offsets[state].data())));

    const __m512i squares =
      _mm512_cvtepi8_epi16(_mm512_castsi512_si256(_mm512_maskz_compress_epi8(bb, AllSquares)));
    const __m512i pcs = _mm512_cvtepi8_epi16(
      _mm512_castsi512_si256(_mm512_maskz_compress_epi8(bb, _mm512_loadu_si512(pieces.data()))));

    const __m512i oriented = _mm512_xor_si512(squares, _mm512_set1_epi16(orient));
    const __m512i relative = _mm512_xor_si512(pcs, _mm512_set1_epi16(i16(8 * perspective)));

    // The list may be partially filled already, so don't write past its end
    _mm512_mask_storeu_epi16(
      write, __mmask32((1ULL << popcount(bb)) - 1),
      _mm512_add_epi16(oriented, _mm512_permutexvar_epi16(relative, offsets)));
}
#endif

}

void BoardState::set(const Position& pos) {
    byColor = {pos.pieces(WHITE), pos.pieces(BLACK)};
    for (PieceType pt = PAWN; pt <= KING; ++pt)
        byType[pt] = pos.pieces(pt);
}

int K14H9::heavy_state(const BoardState& bs, Color perspective) {
    return 3 * side_heavy_state(bs, perspective) + side_heavy_state(bs, ~perspective);
}

int K14H9::piece_state(const BoardState& bs, Color perspective) {
    return 6 * side_state(bs, perspective) + side_state(bs, ~perspective);
}

int K14H9::cache_bucket(const BoardState& bs, Color perspective) {
    const Square ksq      = lsb(bs.pieces(perspective, KING));
    const int    mirrored = file_of(ksq) < FILE_E;
    return (2 * king_bucket(perspective, ksq) + mirrored) * HeavyStateNb
         + heavy_state(bs, perspective);
}

void K14H9::append_diff_indices(Color                               perspective,
                                Square                              ksq,
                                const std::array<Piece, SQUARE_NB>& oldPieces,
                                Bitboard                            oldBB,
                                int                                 oldState,
                                const std::array<Piece, SQUARE_NB>& newPieces,
                                Bitboard                            newBB,
                                int                                 newState,
                                Bitboard                            changedBB,
                                IndexList&                          removed,
                                IndexList&                          added) {
    const u8 orient = orientation(perspective, ksq);

    Bitboard removedBB = changedBB & oldBB;
    Bitboard addedBB   = changedBB & newBB;

    // Pieces which stay in place can still move to another feature block
    if (oldState != newState)
        for (Bitboard bb = oldBB & ~changedBB; bb;)
        {
            const Square s   = pop_lsb(bb);
            const int    rel = int(newPieces[s]) ^ (8 * perspective);
            if (Offsets[oldState][rel] != Offsets[newState][rel])
            {
                removedBB |= s;
                addedBB |= s;
            }
        }

#if defined(USE_AVX512ICL)
    // Dropping the kings only from the masks keeps this branchless
    const __mmask64 oldKings = _mm512_cmpeq_epi8_mask(
      _mm512_and_si512(_mm512_loadu_si512(oldPieces.data()), _mm512_set1_epi8(7)),
      _mm512_set1_epi8(KING));
    const __mmask64 newKings = _mm512_cmpeq_epi8_mask(
      _mm512_and_si512(_mm512_loadu_si512(newPieces.data()), _mm512_set1_epi8(7)),
      _mm512_set1_epi8(KING));
    write_indices(oldPieces, removedBB & ~oldKings, perspective, orient, oldState, removed);
    write_indices(newPieces, addedBB & ~newKings, perspective, orient, newState, added);
#else
    while (removedBB)
    {
        const Square s = pop_lsb(removedBB);
        if (type_of(oldPieces[s]) != KING)
            removed.push_back(u16(make_index(perspective, orient, s, oldPieces[s], oldState)));
    }
    while (addedBB)
    {
        const Square s = pop_lsb(addedBB);
        if (type_of(newPieces[s]) != KING)
            added.push_back(u16(make_index(perspective, orient, s, newPieces[s], newState)));
    }
#endif
}

void K14H9::append_changed_indices(Color             perspective,
                                   Square            ksq,
                                   const BoardState& before,
                                   const BoardState& after,
                                   const DiffType&   diff,
                                   IndexList&        removed,
                                   IndexList&        added) {
    const u8  orient   = orientation(perspective, ksq);
    const int newState = piece_state(after, perspective);
    const int oldState = changes_material(diff) ? piece_state(before, perspective) : newState;

    if (type_of(diff.pc) != KING)
    {
        removed.push_back(u16(make_index(perspective, orient, diff.from, diff.pc, oldState)));
        if (diff.to != SQ_NONE)
            added.push_back(u16(make_index(perspective, orient, diff.to, diff.pc, newState)));
    }

    if (diff.remove_sq != SQ_NONE)
        removed.push_back(
          u16(make_index(perspective, orient, diff.remove_sq, diff.remove_pc, oldState)));

    if (diff.add_sq != SQ_NONE)
        added.push_back(u16(make_index(perspective, orient, diff.add_sq, diff.add_pc, newState)));

    if (oldState == newState)
        return;

    // Without a change of the heavy state, this only happens if a side loses its last pawn
    Bitboard moved = square_bb(diff.from);
    for (Square s : {diff.to, diff.remove_sq, diff.add_sq})
        if (s != SQ_NONE)
            moved |= s;

    for (Color c : {WHITE, BLACK})
        for (PieceType pt = PAWN; pt < KING; ++pt)
        {
            const Piece pc  = make_piece(c, pt);
            const int   rel = int(pc) ^ (8 * perspective);
            if (Offsets[oldState][rel] == Offsets[newState][rel])
                continue;

            for (Bitboard bb = before.pieces(c, pt) & after.pieces(c, pt) & ~moved; bb;)
            {
                const Square s = pop_lsb(bb);
                removed.push_back(u16(make_index(perspective, orient, s, pc, oldState)));
                added.push_back(u16(make_index(perspective, orient, s, pc, newState)));
            }
        }
}

bool K14H9::requires_refresh(const DiffType&   diff,
                             Color             perspective,
                             const BoardState& before,
                             const BoardState& after) {
    // Only moves of our king, promotions and captures of a rook or queen can matter
    const bool candidate = diff.pc == make_piece(perspective, KING) || diff.to == SQ_NONE
                        || (diff.remove_sq != SQ_NONE && type_of(diff.remove_pc) >= ROOK);

    return candidate && cache_bucket(before, perspective) != cache_bucket(after, perspective);
}

}  // namespace Stockfish::Eval::NNUE::Features
