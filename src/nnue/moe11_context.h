// MOE11 context schema. Keep in sync with Stockfish's nnue/moe11_context.h.
#ifndef MOE11_CONTEXT_H
#define MOE11_CONTEXT_H

#include <algorithm>
#include <array>
#include <cstdint>

namespace Moe11 {

constexpr int           MaterialStates = 240;
constexpr int           WingStates     = 5;
constexpr int           ContextCount   = MaterialStates * MaterialStates * WingStates;
constexpr std::uint32_t SchemaHash     = 0x4D4F453Du;

constexpr int relative_pawns(int pieces, int pawns) {
    const int officers = pieces - pawns;
    return pawns == 0 ? 0 : pawns <= officers ? 1 : pawns <= officers + 2 ? 2 : 3;
}

constexpr auto MaterialIds = [] {
    struct Table {
        std::array<std::array<std::array<int, 6>, 4>, 16> ids{};
        int                                               count = 0;
    } table;
    for (int t = 0; t < 16; ++t)
    {
        for (int p = 0; p <= std::min(8, t); ++p)
            for (int h = 0; h < 6; ++h)
                if (constexpr int minimum[] = {1, 3, 1, 3, 0, 1};
                    t - p >= minimum[h] && (h != 4 || t == p))
                    table.ids[t][relative_pawns(t, p)][h] = -1;
        for (auto& row : table.ids[t])
            for (int& id : row)
                if (id == -1)
                    id = table.count++;
    }
    return table;
}();

static_assert(MaterialIds.count == MaterialStates);

// Position::set validates up to 15 non-king pieces and eight pawns per side.
// Expand the relative-pawn classes once so the hot path can index by piece counts.
constexpr auto ByCount = [] {
    std::array<std::array<std::array<std::uint8_t, 8>, 9>, 16> table{};
    for (int t = 0; t < 16; ++t)
        for (int p = 0; p <= std::min(t, 8); ++p)
            for (int h = 0; h < 6; ++h)
                table[t][p][h] = MaterialIds.ids[t][relative_pawns(t, p)][h];
    return table;
}();

struct Side {
    int material;
    int wings;
};

inline Side
side(int pieces, int pawnCount, int rooks, int queens, std::uint64_t bishops, std::uint64_t pawns) {
    constexpr std::uint64_t Dark = 0x55AA55AA55AA55AAULL;
    constexpr std::uint64_t Left = 0x0F0F0F0F0F0F0F0FULL;
    const int  total   = pieces - 1;
    const bool pair    = bool(bishops & Dark) & bool(bishops & ~Dark);
    const bool support = total - pawnCount + pair > 2 * rooks + 3 * queens;
    const int  heavy   = 2 * (!queens + !(queens | rooks)) + support;
    return {ByCount[total][pawnCount][heavy], bool(pawns & Left) + 2 * bool(pawns & ~Left)};
}

inline int context(Side own, Side enemy) {
    // Wing masks are none, left, right, both, in that order.
    constexpr int wing[4][4] = {{4, 4, 4, 2}, {4, 4, 3, 2}, {4, 3, 4, 2}, {1, 1, 1, 0}};
    return (own.material * MaterialStates + enemy.material) * WingStates + wing[own.wings][enemy.wings];
}

}  // namespace Moe11

#endif
