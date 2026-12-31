# Should the parent trust a child's fail high from a reduced search?

Base master 288d1d9. When a reduced child fails high, master's parent drops the move without any check.
`verify.patch` adds the check: search the child again at `newDepth - rvOff` when the reduction was at least `rvRed` plies
and the kind of fail high is in `rvMask` (see the comment in the patch). Defaults reproduce master (bench 2753196).

## How often is the rejection wrong? (`run_probe.sh`, `an.py`)
2.6 million rejected moves in three runs, reduced by 2+ plies; "wrong" = overturned at newDepth+2:

| cause of the child's fail high | share of all rejections | wrong |
|---|---|---|
| its ttMove | 5.2% | 4.0-4.1% |
| a move, no ttMove stored | 7.9% | 4.1-4.3% |
| another move than its ttMove | 0.2% | 9.5-11.7% (comparable ttMove ones: 5.4-5.6%) |
| no move (null move, futility, ...) | 78% | 1.0% |
| TT cutoff | 3.9% | 2.1-2.2% |

Moves with cause 2 or 3 are wrong in about 9.5% of cases within 10 units of alpha and 0.6% beyond 120.
The check finds about 56% of the wrong ones.

## Does it rescue root moves that master misses? (`run_trap.sh`, `pool_trap.py`)
1364 positions where master's searches had disagreed, new searches; share with the better move at 8M nodes against master 69.0%:
full rule -2.8 [-5.6, -0.1], one ply shallower -1.0 [-3.9, 2.0], switched only -1.0 [-4.0, 1.7], ttMove only -3.2 [-6.1, -0.4].

## Games against master (`games.sh`, fixed nodes)

| check | nodes | Elo | games |
|---|---|---|---|
| no ttMove or switched, at depth-2 (`rvMask=6`) | 20k | -18.3 +- 4.1 | 10000 |
| same | 100k | -18.7 +- 8.3 | 1600 |
| one ply shallower (`rvMask=6 rvRed=3 rvOff=2`) | 20k | -8.7 +- 4.4 | 8400 |
| switched only (`rvMask=4`) | 20k+100k | -1.7 +- 3.0 | 17600 |
| ttMove only, control (`rvMask=1`) | 20k | -17.1 +- 4.2 | 9200 |
| `rvMask=6` within 30 units of alpha (`rvGap=30`) | 20k | -9.8 +- 4.5 (two runs: -6.5, -19.5) | 8000 |
| every kind within 10 units of alpha (`rvMask=31 rvGap=10`) | 20k | -20.9 +- 5.5 | 5200 |

No version gains.
