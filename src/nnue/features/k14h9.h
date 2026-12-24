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

#ifndef NNUE_FEATURES_K14H9_H_INCLUDED
#define NNUE_FEATURES_K14H9_H_INCLUDED

#include <array>

#include "../../misc.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish {
class Position;
}

namespace Stockfish::Eval::NNUE::Features {

// The piece placement of one position. The accumulator stack keeps one per ply, so that
// features depending on more than the moved pieces can be updated lazily.
struct BoardState {
    std::array<Bitboard, COLOR_NB>      byColor;
    std::array<Bitboard, PIECE_TYPE_NB> byType;  // unused for ALL_PIECES

    void set(const Position& pos);

    Bitboard pieces(Color c, PieceType pt) const { return byColor[c] & byType[pt]; }
};

// Feature K14H9: Combination of the position of own king (14 buckets), the material state
// and the piece-square positions of all pieces but the kings, see KingRelations for those.
// Position mirrored such that king is always on e..h files.
//
// Each side is in one of three heavy states: no rook or queen, some rook but no queen, or
// some queen. How the resulting 9 states are used depends on the piece:
//   knights, bishops: all 9 states, the 4 queenless ones are split by pawn presence (17)
//   rooks:            the same, for the states possible with that rook on the board (10)
//   queens:           the heavy state of the other side (3)
//   pawns:            whether each side has any rook or queen (4)
// Pawn presence is that of both sides, but if only one side has rooks just its own counts.
class K14H9 {
   public:
    // Hash value embedded in the evaluation file
    static constexpr u32 HashValue = 0x1b7ad3c9u;

    static constexpr int KingBucketNb  = 14;
    static constexpr int HeavyStateNb  = 9;
    static constexpr int PieceStateNb  = 36;
    static constexpr int MinorStateNb  = 17;
    static constexpr int RookStateNb   = 10;
    static constexpr int QueenStateNb  = 3;
    static constexpr int PawnStateNb   = 4;
    static constexpr int PawnSquareNb  = 48;
    static constexpr int CacheBucketNb = 2 * KingBucketNb * HeavyStateNb;

    // Number of features per king bucket
    static constexpr IndexType BucketDimensions =
      SQUARE_NB * (4 * MinorStateNb + 2 * RookStateNb + 2 * QueenStateNb)
      + PawnSquareNb * 2 * PawnStateNb;

    // Number of feature dimensions
    static constexpr IndexType Dimensions = KingBucketNb * BucketDimensions;

    // clang-format off
    static constexpr u8 KingBuckets[SQUARE_NB] = {
         3,  2,  1,  0,  0,  1,  2,  3,
         7,  6,  5,  4,  4,  5,  6,  7,
        10, 10,  9,  8,  8,  9, 10, 10,
        11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12,
        12, 12, 12, 12, 12, 12, 12, 12,
        13, 13, 13, 13, 13, 13, 13, 13,
        13, 13, 13, 13, 13, 13, 13, 13,
    };
    // clang-format on

    // Maximum number of simultaneously active features.
    static constexpr IndexType MaxActiveDimensions = 32;
    using IndexList                                = ValueList<u16, MaxActiveDimensions>;
    using DiffType                                 = DirtyPiece;

    // Whether the move is a capture or a promotion
    static bool changes_material(const DiffType& diff) {
        return diff.to == SQ_NONE || (diff.remove_sq != SQ_NONE && diff.add_sq == SQ_NONE);
    }

    static int king_bucket(Color perspective, Square ksq) {
        return KingBuckets[int(ksq) ^ (56 * perspective)];
    }

    // Combined heavy state of both sides, 3 * own + opponent
    static int heavy_state(const BoardState& bs, Color perspective);

    // Heavy state and pawn presence of both sides
    static int piece_state(const BoardState& bs, Color perspective);

    // King bucket, mirroring and heavy state. The accumulator cache is used to update after
    // moves changing this. That is also faster if only few pieces change their feature block,
    // as the weights to change them directly are rarely in the CPU caches.
    static int cache_bucket(const BoardState& bs, Color perspective);

    // Appends the differences between two piece arrays which have the same king bucket.
    // The indices are relative to that bucket.
    static void append_diff_indices(Color                               perspective,
                                    Square                              ksq,
                                    const std::array<Piece, SQUARE_NB>& oldPieces,
                                    Bitboard                            oldBB,
                                    int                                 oldState,
                                    const std::array<Piece, SQUARE_NB>& newPieces,
                                    Bitboard                            newBB,
                                    int                                 newState,
                                    Bitboard                            changedBB,
                                    IndexList&                          removed,
                                    IndexList&                          added);

    // Appends the differences caused by a move which doesn't change the king bucket.
    // The indices are relative to that bucket.
    static void append_changed_indices(Color             perspective,
                                       Square            ksq,
                                       const BoardState& before,
                                       const BoardState& after,
                                       const DiffType&   diff,
                                       IndexList&        removed,
                                       IndexList&        added);

    // Returns whether a move changes the cache bucket
    static bool requires_refresh(const DiffType&   diff,
                                 Color             perspective,
                                 const BoardState& before,
                                 const BoardState& after);
};

}  // namespace Stockfish::Eval::NNUE::Features

#endif  // #ifndef NNUE_FEATURES_K14H9_H_INCLUDED
