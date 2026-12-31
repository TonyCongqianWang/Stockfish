# Can master's search stay blind to a good root move?

Base: master 288d1d9, one thread, fixed nodes. "Better move" means better by at least 25 internal
units according to Stockfish itself, searching each move alone with 4N nodes. That is a judgement by
the same engine, not ground truth. Brackets are 95% intervals.

## 1. Does a stuck search recover worse than a new one? (`run.sh`, `pool_trap.py`)
A search of N nodes missed the better move. Share that has it after 8N total nodes:

| N | positions | new search | stuck search continued | difference |
|---|---|---|---|---|
| 1M | 1006 | 70.1% | 65.3% | -4.8 [-7.9, -1.4] |
| 4M | 433 | 70.4% | 61.0% | -9.5 [-14.5, -4.2] |

Yes. About two thirds escape. Refutations of the missed move break about 2.6 times as often per search
as those of other moves, but having more broken refutations does not predict staying stuck.

## 2. What holds it? (`ARMS=1 run.sh`, `pool_arms.py`)
Stuck state rebuilt exactly, part of the memory erased, then 4N more nodes. Share that finds the move:

| erased | N=1M, 1046 positions | N=4M, 232 positions | both |
|---|---|---|---|
| nothing | 61.9% | 51.7% | 60.0% |
| histories | 61.4% | 54.7% | 60.2% (+0.2 [-2.7, 2.9]) |
| transposition table | 64.7% | 53.9% | 62.8% (+2.7 [-0.1, 5.6]) |
| both | 67.6% (+5.7 [2.6, 8.8]) | 63.4% (+11.6 [4.3, 19.0]) | 66.8% (+6.8 [4.0, 9.6]) |

Only erasing both clearly helps. The gain is larger at 4M in this sample; `pool_arms.py` prints the
interval of the 4M minus 1M contrast at each checkpoint. It was not a planned test.
This selects searches that were wrong; it does not show that erasing memory gains Elo, because searches
that were right would lose their work too.

## 3. Moves that every search misses (`SYS=1 run.sh`, `pool_miss.py`)
Positions where four differently perturbed searches agree, yet another move is clearly better:

| N | positions | missed by all | neither arm chose it at 8N |
|---|---|---|---|
| 1M | 2038 | 38 (1.9%) | 22 of 38 |
| 4M | 596 | 10 (1.7%) | 6 of 10 |

These cannot come from one search trapping itself.

## 4. Network rotation (`rotate.sh`)
Patch v13 rotating 8 networks vs only its first network, 1 thread, 100k nodes per move, slice 4096:
+12.1 +- 3.7 Elo, 9400 games, pentanomial [26, 1012, 2301, 1331, 30]. This cannot separate escaping
blindness from better average evaluation.
