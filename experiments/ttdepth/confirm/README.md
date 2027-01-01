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
