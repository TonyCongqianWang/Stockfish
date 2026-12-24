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

#ifndef NNUE_FEATURES_KING_RELATIONS_H_INCLUDED
#define NNUE_FEATURES_KING_RELATIONS_H_INCLUDED

#include "../../misc.h"
#include "../../types.h"
#include "../nnue_common.h"
#include "k14h9.h"

namespace Stockfish::Eval::NNUE::Features {

// Features which depend on the exact squares of the kings. They aren't cached.
//   King pair: both king squares and the heavy state of both sides. Always exactly one.
//   X-ray:     a slider and the opposing king on a common line, no matter what is between.
// Position mirrored such that our king is always on e..h files.
class KingRelations {
   public:
    // Hash value embedded in the evaluation file
    static constexpr u32 HashValue = 0x7d20f6e5u;

    static constexpr IndexType KingPairDimensions =
      K14H9::HeavyStateNb * (SQUARE_NB / 2) * SQUARE_NB;

    // Slider and king squares on a common line, summed over bishop, rook and queen. For
    // their sliders our king is on half of the squares only.
    static constexpr IndexType OurXrayDimensions   = 560 + 896 + 1456;
    static constexpr IndexType TheirXrayDimensions = OurXrayDimensions / 2;

    // Number of feature dimensions
    static constexpr IndexType Dimensions =
      KingPairDimensions + OurXrayDimensions + TheirXrayDimensions;

    // Sliders are limited by promotions to 9 + 2 + 2 per side
    using IndexList = ValueList<u16, 32>;

    static void append_active_indices(Color perspective, const BoardState& bs, IndexList& active);

    // Whether a move can change any of these features
    static bool is_affected_by(const DirtyPiece& diff) {
        constexpr unsigned Relevant = 1 << BISHOP | 1 << ROOK | 1 << QUEEN | 1 << KING;
        return (Relevant >> type_of(diff.pc) & 1) | (diff.to == SQ_NONE)
             | (diff.remove_sq != SQ_NONE && (Relevant >> type_of(diff.remove_pc) & 1));
    }

    // Both positions must have the same orientation
    static void append_changed_indices(Color             perspective,
                                       const BoardState& before,
                                       const BoardState& after,
                                       const DirtyPiece& diff,
                                       IndexList&        removed,
                                       IndexList&        added);
};

}  // namespace Stockfish::Eval::NNUE::Features

#endif  // #ifndef NNUE_FEATURES_KING_RELATIONS_H_INCLUDED
