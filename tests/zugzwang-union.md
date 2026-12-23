### Combined zugzwang test suite

I collected the available test positions into [zugzwang-union.epd](https://github.com/TonyCongqianWang/Stockfish/blob/e456009cbd3fe31f5f1c945dca216df0c1c842bb/tests/zugzwang-union.epd), with 993 unique starts (deduplicated by board, side to move, castling rights and en passant; move counters retained).

**Breakdown**

- 49 published best-move test positions: 46 from [Allgeuer](https://github.com/pb00068/Stockfish/blob/nullmoves/Zugzwang-AllgeuerExtended.epd), plus the three non-overlapping positions from [SpillTheTea](https://github.com/Spill-The-Tea/SpilltheTea_EPD_Testsuite/blob/master/EPD_Repository/Zugzwang.epd). Allgeuer's accepted moves take precedence where the suites overlap.
- 461 original mating problems: 160 from the first STPDB study, 300 from the later short-mate study, and one Giegold example. The 300 consist of 200 STPDB, 93 Ellerman/Morra and 7 Lichess puzzles. Sources are recorded per row. The original White-to-play position requires the engine to discover the winning first move.
- 461 corresponding Black-to-play positions, immediately after White's correct first move. These are the positions verified as mating zugzwangs: Black is not in check, every legal defense permits the short mate, and a hypothetical pass delays the mate. This is a mate-distance condition, not necessarily a change in theoretical win/draw/loss.
- 22 tablebase-verified seven-piece positions from [Elkies's analysis](https://www.chabris.com/pub/acj/extra/Elkies/Elkies05.html): 11 pairs of identical boards, with White winning if Black moves and drawing if White moves.

The 993 starts are **not 993 independently verified immediate zugzwangs**. In particular, the 461 original mating-problem positions are useful precursor tests, not necessarily immediate zugzwangs. The defender starts and original puzzle starts have separate IDs, ending in `:defender` and `:root`, respectively. Excluding the original starts leaves 532 positions (461 mating-zugzwang starts, 49 published test positions, 22 mutual-zugzwang positions).

The mating rows use signed Matetrack mate notation (`bm #N`); the published best-move rows use accepted SAN moves; the mutual-zugzwang rows use win/draw labels in `c0`. These categories should be scored separately. A failure to find mate in a known draw is not a regression. The tests are being evaluated at multiple matched search settings and TT-index seeds.

Source: [STPDB](https://www.kunstschach.ch/pdb.html), the [UAPA publications](https://www.problemistasajedrez.com.ar/publicaciones-de-la-uapa/), Lichess, [Matetrack/Matedtrack](https://github.com/vondele/matetrack), and the published suites linked above.
