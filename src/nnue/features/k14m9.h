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

// Definition of input features K14M9 of NNUE evaluation function

#ifndef NNUE_FEATURES_K14M9_H_INCLUDED
#define NNUE_FEATURES_K14M9_H_INCLUDED

#include <array>

#include "../../misc.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish {
class Position;
}

namespace Stockfish::Eval::NNUE::Features {

// Feature K14M9: Combination of the own king bucket (14, mirrored such that the
// king is always on e..h files), a material state and piece-square positions.
// Every piece type only distinguishes the material states which are relevant
// for it.
//
// The heavy state of a side is 2 with a queen, otherwise 1 with a rook and
// otherwise 0.
//   knights, bishops: both heavy states, and which sides have pawns if there is
//   no queen (17) rooks:            the same, restricted to the states with
//   such a rook (10) queens:           the heavy state of the other side (3)
//   pawns:            which sides have a rook or queen (4)
//   kings:            the exact squares of both kings and both heavy states (9)
//
// The features of the kings are stored in the king bucket, so an own king move
// within a bucket is updated like the move of any other piece.
class K14M9 {
   public:
    // Hash value embedded in the evaluation file
    static constexpr u32 HashValue = 0x3d92c5b7u;

    static constexpr int KingBucketNb  = 14;
    static constexpr int MinorStateNb  = 17;
    static constexpr int RookStateNb   = 10;
    static constexpr int QueenStateNb  = 3;
    static constexpr int PawnStateNb   = 4;
    static constexpr int HeavyStateNb  = 9;
    static constexpr int MaterialNb    = 36;
    static constexpr int MaxBucketSize = 8;

    // Number of features per king bucket, without those of the kings
    static constexpr IndexType PieceDimensions =
      SQUARE_NB * (4 * MinorStateNb + 2 * RookStateNb + 2 * QueenStateNb + 2 * PawnStateNb);

    // Number of king features per own king square
    static constexpr IndexType KingDimensions = HeavyStateNb * SQUARE_NB;

    // Number of feature dimensions (109,824)
    static constexpr IndexType Dimensions =
      KingBucketNb * PieceDimensions + SQUARE_NB / 2 * KingDimensions;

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

    // What the features depend on besides the moved pieces
    struct State {
        std::array<Square, COLOR_NB> ksq;
        u8                           material;  // heavy state and pawn presence, 6 * white + black
    };

    static State state(const Position& pos);

    // Accumulators can be updated directly between positions with the same king bucket,
    // mirroring and material
    static bool same_group(const State& a, const State& b, Color perspective);

    // The accumulator cache has an entry for each king bucket, mirroring and heavy state
    static constexpr int CacheBucketNb = 2 * KingBucketNb * HeavyStateNb;
    static int           cache_bucket(const State& st, Color perspective);

    // First feature of the king bucket. All other indices are relative to it.
    static IndexType bucket_offset(Color perspective, Square ksq);

    // Write the feature indices of the given pieces to an empty list. The kings are not allowed.
    static void write_indices(const std::array<Piece, SQUARE_NB>& pieces,
                              Bitboard                            bb,
                              Color                               perspective,
                              const State&                        st,
                              IndexList&                          out);

    // Index of the king feature within its king bucket
    static u16 make_king_index(Color perspective, const State& st);

    // Get a list of indices for recently changed features, given the state before the move
    static void append_changed_indices(Color           perspective,
                                       const State&    before,
                                       const DiffType& diff,
                                       IndexList&      removed,
                                       IndexList&      added);
};

}  // namespace Stockfish::Eval::NNUE::Features

#endif  // #ifndef NNUE_FEATURES_K14M9_H_INCLUDED
