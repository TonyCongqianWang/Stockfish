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

#ifndef NNUE_FEATURES_PIECE_COUNTS_INCLUDED
#define NNUE_FEATURES_PIECE_COUNTS_INCLUDED

#include "pp_3wide.h"

namespace Stockfish::Eval::NNUE::Features {

struct PieceCounts {
    static constexpr u32       HashValue  = 0xC032000A;
    static constexpr IndexType Dimensions = 5 * COLOR_NB * 3;
    static constexpr IndexType IndexBase  = PP_3Wide::IndexBase + PP_3Wide::Dimensions;

    static constexpr IndexType index(Color perspective, Piece pc, int count) {
        return IndexBase + 3 * (2 * (type_of(pc) - PAWN) + (color_of(pc) != perspective)) + count;
    }

    static void list_active_rows(Color, const Position&, const ThreatWeightType*, RowLists&);

    static void list_changed_rows(Color perspective, const DirtyCounts& diff,
                                  const ThreatWeightType* weights, RowLists& lists, bool takeBack) {
        for (int i = 0; i < diff.size; ++i)
        {
            const auto& change = diff.changes[i];
            const auto  lower  = index(perspective, change.pc, change.lower);
            const bool  add    = change.increase != takeBack;
            lists.push(RowLists::fetched_row(weights, lower), !add);
            lists.push(RowLists::fetched_row(weights, lower + 1), add);
        }
    }
};

}  // namespace Stockfish::Eval::NNUE::Features

#endif
