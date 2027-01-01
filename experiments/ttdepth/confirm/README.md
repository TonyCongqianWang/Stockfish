# Confirmation test of the 2-ply re-search skip

Engine: master 288d1d9 + `fuzz.patch`. `rsGap=2` is `../research/skip2.patch`: at non-PV nodes a reduced fail high is trusted without
the re-search if that would add at most 2 plies. Both sides run the same binary, one thread, 16 MB hash, UHO_Lichess_4852_v1.

Plan, fixed before the first game:
- 10+0.1, 14 machines (seeds 901-914), 36 chunks of 80 games each: **40320 games**, half of them plain and half fuzzed.
- Plain: master's constants. Fuzzed: 43 constants for reductions, re-searches and pruning change by up to 15% each, new random values
  for every chunk, always the same for both sides. This asks whether the gain depends on master's exact tuning.
- Main result: all games pooled. Second: plain and fuzzed separately. No early stop, no earlier games are added.
- Expected error about +-1.7 Elo pooled, +-2.4 for each half.

Run: `../setup.sh`, `setup.sh`, then `confirm.py SEED 36 80 10+0.1 LOG`; `sum.py LOG...` pools.

## Result (40320 games, complete, no errors)

| Games at 10+0.1 | Games | Elo | z | Pentanomial |
|---|---|---|---|---|
| Plain | 20160 | +1.74 +- 2.28 | 1.50 | 6, 2199, 5571, 2296, 8 |
| Fuzzed | 20160 | +0.83 +- 2.26 | 0.72 | 6, 2194, 5635, 2236, 9 |
| **All (main result)** | 40320 | **+1.28 +- 1.61** | 1.57 | 12, 4393, 11206, 4532, 17 |

**Not confirmed**: the interval includes zero. The +2.6 of the earlier games was probably too high; anything from about 0 to +3 fits.
Plain and fuzzed do not differ measurably, so nothing shows that the effect depends on master's exact constants.

Only for orientation, since it breaks the plan and includes games that led to this candidate: with the earlier 5+0.05 games
+1.63 +- 1.44 (50920 games), with all earlier games except the selection run +1.96 +- 1.20 (82520 games).

Three machines were restarted during the match; unfinished chunks were thrown away unseen and replayed in full with the same seed.
