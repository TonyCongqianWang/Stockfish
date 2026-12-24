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
//Definition of input features KingRelations of NNUE evaluation function

#include "king_relations.h"

#include <array>

#include "../../attacks.h"
#include "../../bitboard.h"
#include "../../misc.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish::Eval::NNUE::Features {

namespace {

// [their slider][type - BISHOP][slider square][king square], oriented. 0 if not on a line,
// which is the index of an impossible king pair.
using XrayTable = std::array<std::array<std::array<std::array<u16, SQUARE_NB>, SQUARE_NB>, 3>, 2>;

constexpr XrayTable init_xray_table() {
    XrayTable table{};
    IndexType index = KingRelations::KingPairDimensions;
    for (int theirs = 0; theirs < 2; ++theirs)
        for (PieceType pt : {BISHOP, ROOK, QUEEN})
            for (Square from = SQ_A1; from <= SQ_H8; ++from)
                for (Square ksq = SQ_A1; ksq <= SQ_H8; ++ksq)
                    if ((Attacks::attacks_bb(pt, from) & (1ULL << ksq))
                        && (!theirs || file_of(ksq) >= FILE_E))
                        table[theirs][pt - BISHOP][from][ksq] = u16(index++);
    return table;
}

constexpr XrayTable XrayIndices = init_xray_table();

u16 king_pair_index(int heavyState, u8 orient, Square ourKsq, Square theirKsq) {
    const int ours   = int(ourKsq) ^ orient;
    const int theirs = int(theirKsq) ^ orient;
    const int ours32 = 4 * (ours >> 3) + (ours & 3);
    return u16((heavyState * 32 + ours32) * SQUARE_NB + theirs);
}

// Appends the x-rays of all sliders of the given color
void append_xrays(Color                     perspective,
                  u8                        orient,
                  const BoardState&         bs,
                  Color                     sliderColor,
                  Square                    ksq,
                  KingRelations::IndexList& out) {
    const auto&    table = XrayIndices[sliderColor != perspective];
    const Bitboard diag  = Attacks::attacks_bb(BISHOP, ksq);
    const Bitboard orth  = Attacks::attacks_bb(ROOK, ksq);
    Bitboard       bb    = bs.byColor[sliderColor]
                & ((diag & (bs.byType[BISHOP] | bs.byType[QUEEN]))
                   | (orth & (bs.byType[ROOK] | bs.byType[QUEEN])));
    while (bb)
    {
        const Square s  = pop_lsb(bb);
        const int    pt = bs.byType[QUEEN] & s ? QUEEN : diag & s ? BISHOP : ROOK;
        out.push_back(table[pt - BISHOP][int(s) ^ orient][int(ksq) ^ orient]);
    }
}

}

void KingRelations::append_active_indices(Color             perspective,
                                          const BoardState& bs,
                                          IndexList&        active) {
    const Square ourKsq   = lsb(bs.pieces(perspective, KING));
    const Square theirKsq = lsb(bs.pieces(~perspective, KING));
    const u8     orient   = u8(OrientTBL[ourKsq]) ^ u8(56 * perspective);

    active.push_back(
      king_pair_index(K14H9::heavy_state(bs, perspective), orient, ourKsq, theirKsq));
    append_xrays(perspective, orient, bs, perspective, theirKsq, active);
    append_xrays(perspective, orient, bs, ~perspective, ourKsq, active);
}

void KingRelations::append_changed_indices(Color             perspective,
                                           const BoardState& before,
                                           const BoardState& after,
                                           const DirtyPiece& diff,
                                           IndexList&        removed,
                                           IndexList&        added) {
    const Square ourKsq   = lsb(after.pieces(perspective, KING));
    const Square theirKsq = lsb(after.pieces(~perspective, KING));
    const u8     orient   = u8(OrientTBL[ourKsq]) ^ u8(56 * perspective);
    const bool   kingMove = type_of(diff.pc) == KING;

    if (kingMove || K14H9::changes_material(diff))
    {
        const u16 oldPair = king_pair_index(K14H9::heavy_state(before, perspective), orient,
                                            lsb(before.pieces(perspective, KING)),
                                            lsb(before.pieces(~perspective, KING)));
        const u16 newPair =
          king_pair_index(K14H9::heavy_state(after, perspective), orient, ourKsq, theirKsq);
        if (oldPair != newPair)
        {
            removed.push_back(oldPair);
            added.push_back(newPair);
        }
    }

    // All sliders of the other side can be affected if a king moves
    const Color kingColor = color_of(diff.pc);
    if (kingMove)
    {
        append_xrays(perspective, orient, before, ~kingColor, diff.from, removed);
        append_xrays(perspective, orient, after, ~kingColor, diff.to, added);
    }

    // Other than that, only the pieces which moved, appeared or disappeared matter. In king
    // moves these are a captured piece, which has been handled above, and a castling rook.
    const auto append = [&](Square s, Piece pc, IndexList& out) {
        const PieceType pt = type_of(pc);
        if (pt < BISHOP || pt == KING)
            return;
        const bool   theirs = color_of(pc) != perspective;
        const Square ksq    = theirs ? ourKsq : theirKsq;
        const u16    index  = XrayIndices[theirs][pt - BISHOP][int(s) ^ orient][int(ksq) ^ orient];
        if (index)
            out.push_back(index);
    };

    if (!kingMove)
    {
        append(diff.from, diff.pc, removed);
        if (diff.to != SQ_NONE)
            append(diff.to, diff.pc, added);
    }
    if (diff.remove_sq != SQ_NONE && !(kingMove && color_of(diff.remove_pc) != kingColor))
        append(diff.remove_sq, diff.remove_pc, removed);
    if (diff.add_sq != SQ_NONE)
        append(diff.add_sq, diff.add_pc, added);
}

}  // namespace Stockfish::Eval::NNUE::Features
