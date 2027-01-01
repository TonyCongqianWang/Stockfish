# TT depth in search.cpp: results

Knob engine vs master 288d1d9, 1 thread, 16 MB hash, UHO_Lichess_4852_v1, 95% intervals.

## Candidate (Step 13): `spA=130 spB=80 spK=6`

| Test | Games | Elo |
|---|---|---|
| Discovery, 20k nodes (selected on this, do not count) | 9000 | +3.05 ± 4.14 |
| 3 replications, 20k nodes | 40200 | +2.90 ± 1.98 |
| 60k nodes | 3600 | +4.44 ± 5.96 |
| 5+0.05 real clock, first round | 12800 | -0.71 ± 2.97 |
| 5+0.05 real clock, second round (seeds 71-86, game count fixed in advance) | 25600 | +0.69 ± 2.09 |
| **5+0.05 real clock, all** | 38400 | **+0.23 ± 1.71** |

The fixed-node gain is significant, the real-clock test does not confirm it.
No speed loss was found at equal node counts (about 280 position pairs).

## Everything else (20k nodes unless noted)

| Idea | Knobs | Games | Elo |
|---|---|---|---|
| Child futility, TT-raised eval, margin x0.25 at depth >= 6 | fpRaiseMul=256 fpRaiseMinD=6 | 6000 | -17.39 ± 5.08 |
| margin x0.5 | fpRaiseMul=512 | 6000 | -6.49 ± 5.13 |
| margin x0.5 if ttDepth >= depth-4 | fpRaiseMul=512 fpRaiseK=4 | 6600 | -4.95 ± 4.77 |
| margin x0.75 | fpRaiseMul=768 | 6000 | +2.55 ± 4.99 |
| margin x0.75, rerun | fpRaiseMul=768 | 7200 | -0.43 ± 4.70 |
| margin x1.27 | fpRaiseMul=1300 | 5400 | -0.06 ± 5.48 |
| margin shrinking with TT depth | fpDepthC=25 fpRaiseK=5 | 6000 | -1.33 ± 5.14 |
| No child futility on deep upper bound | fpLowK=1 | 6000 | -3.76 ± 5.13 |
| Child futility with quiet ttMove | fpQuietK=1 | 6000 | -5.68 ± 5.08 |
| Parent futility capped by TT | ppK=2 | 6600 | -2.53 ± 4.82 |
| No NMP on deep upper bound | nmpK=4 | 6000 | -1.27 ± 4.59 |
| Blend eval when TT is shallow | blendK=3 | 6600 | -1.95 ± 4.92 |
| ProbCut guard needs TT depth | pcK=4 | 6000 | -4.29 ± 5.13 |
| More LMR on deep fail low | lmrK=2 / lmrK=0 | 6000 / 6000 | -0.29 ± 5.14 / +0.29 ± 5.05 |
| IIR on shallow ttMove | iirK=5 | 6000, 10200, 10200 | +3.59 ± 5.19, -3.92 ± 3.88, +1.06 ± 3.87 |
| same, 60k nodes | iirK=5 | 3600, 2400 | -0.97 ± 5.89, +2.03 ± 7.33 |
| IIR on shallow ttMove | iirK=4 | 10800 | -3.80 ± 3.81 |
| Fail-low mirror of Step 13 | loA=150 loB=80 loK=4 | 9600 | -1.85 ± 4.04 |
| Step 13, gentler slope | spA=250 spB=50 spK=6 | 8400 | +0.66 ± 4.39 |
| Step 13, smaller base | spA=50 spB=80 spK=6 | 12600 | +0.50 ± 3.52 |
| Step 13, wider window | spA=130 spB=80 spK=9 | 10800 | -4.09 ± 3.76 |
| Step 13, cut nodes only | spCut=1 spA=130 spB=80 spK=6 | 12600 | +2.79 ± 3.50 |
| Step 13, cut nodes, smaller base | spCut=1 spA=50 spB=80 spK=6 | 13200 | -0.16 ± 3.48 |

## Generalizing `futilityMult -= 20 * !ss->ttHit` (child futility, 20k nodes)

`ttBase=9` raises the multiplier to offset the larger number of penalized nodes.

| Smaller margin when | Knobs | Games | Elo |
|---|---|---|---|
| no searched TT value | ttMode=1 | 13200 | +1.45 ± 3.42 |
| no searched TT value | ttMode=1 ttBase=9 | 13200 | -2.16 ± 3.41 |
| ttDepth < depth - 3 | ttMode=2 ttGK=3 ttBase=9 | 13200 | -0.87 ± 3.48 |
| ttDepth < depth | ttMode=2 ttGK=0 ttBase=9 | 13200 | +1.63 ± 3.48 |
| 2.5 per ply of depth gap, up to 20 | ttMode=3 ttBase=9 | 7800 | +2.23 ± 4.60 |
| miss 20, static eval only 10, searched 0 | ttMode=4 | 13200 | -0.50 ± 3.42 |

The two best were replicated with fresh seeds (101-106). Fresh games only:

| Variant | Games | Elo |
|---|---|---|
| ttMode=3 ttBase=9 | 37800 | -1.63 ± 2.03 |
| ttMode=2 ttGK=0 ttBase=9 | 33000 | +1.11 ± 2.16 |

Neither shows a gain. The second could still be worth about 1 Elo, which this
setup cannot resolve; it was not tested on a real clock.

## Using refutations (see `verify/`, `research/`, `ideas/`)

Checking doubtful fail highs with extra searches loses Elo. About 30 ways to use refutations without extra searches gave no gain.
Best candidate: no re-search after a reduced fail high at non-PV nodes if it would add at most 2 plies (`research/skip2.patch`),
+2.6 +- 1.8 over 42200 games after the run that selected it.
A larger test fixed in advance did not confirm it: **+1.28 +- 1.61** over 40320 games at 10+0.1, half with fuzzed constants (`confirm/`).
