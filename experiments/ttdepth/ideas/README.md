# Using refutations without extra searches

`ideas.patch` contains the switches of `../research` plus the ones below (0 = master); build with `setup.sh`, play with `screen.sh`,
trap test with `run_trap.sh`. "Refuted" means: the stored ttMove was a fail high above alpha but failed low when searched here.
Elo against master, 95% intervals. First runs are 20k nodes per move; ideas with a good first run were replayed with fresh games.

| idea | first run (games) | replays only |
|---|---|---|
| store a cutoff after a refuted ttMove 3 plies shallower (`swD=3`) | +2.4 +- 6.2 (4000) | 20k: +2.2 +- 2.9 (18000); 100k: -1.2 +- 3.7 (8600); 5+0.05: +0.2 +- 5.1 (4200) |
| same with 1 / 2 / 4 / 6 plies | +0.4 / -4.8 / +2.7 / -0.4, each about +- 6 | |
| penalty for a refuted ttMove (`ttMal=100`) | +4.1 +- 6.7 (3600) | -0.1 +- 2.9 (19200) |
| three times stronger (`ttMal=300`) | -0.8 +- 6.3 (4000) | |
| re-search 1 ply shallower after a refuted fail high at the node (`rcD=1`) | +4.1 +- 6.3 (4000) | 20k: +0.4 +- 2.9 (18000); 100k: +1.0 +- 7.9 (1800) |
| 2 plies shallower (`rcD=2`) | +0.3 +- 5.9 (4400) | |
| cutoffs after a refuted ttMove not in cutoffCnt (`swC=1`) | -4.6 +- 6.3 (4000) | |
| refuted table value no longer used as eval (`evR=1`) | -1.7 +- 6.6 (3600) | |
| re-search in two steps if it adds 4+ / 2+ plies (`stG`) | -5.1 +- 6.3 / -18.0 +- 5.7 | |
| bonus for near misses, mild / strong (`nmB`) | -4.7 +- 6.1 / -54.6 +- 6.0 | |
| penalty for misses by 150+, mild / strong (`fmB`) | -2.4 +- 6.0 / -16.7 +- 6.7 | |
| penalty for every reduced fail low, 300 / 1000 (`fmB fmM=0`) | -13.5 +- 6.3 / -48.8 +- 6.5 | |
| bonus for the previous move if it beat our stored refutation (`pmS`) | -2.0 +- 6.1 (4000) | |
| rest of the node 1 ply deeper / shallower after a refuted ttMove (`rdD`) | -0.1 +- 5.8 / -1.7 +- 6.3 | |
| no reductions of exactly one ply: full depth / two plies (`snap`) | -3.0 +- 5.9 / +0.6 +- 6.0 | |
| `rcD=1 ttMal=100 rsGap=1` together | +0.3 +- 3.9 (10000) | |
| `rcD=1 rsGap=1` together | -0.6 +- 4.1 (9600) | |

## Trap test

1498 positions where master's searches had disagreed, new searches; share with the better move at 8M nodes against master (68.8%):
`swD=3` +1.3 [-1.5, +3.8], `swD=6` -3.4 [-6.1, -0.8], `rcD=1` -0.8 [-3.4, +1.7], `rsGap=1` -1.3 [-4.0, +1.3].
Trusting doubtful cutoffs less does not free stuck searches.
