# Can a reduced fail high be trusted without the re-search? What to do after a refutation?

Base: master `288d1d9` (bench 2753196). `research.patch` adds switches (0 = master); build with `setup.sh`, play with `games.sh`.
`skip2.patch` is the 2-ply version alone as a two-line change to master (bench 2043819, same as `rsGap=2`).

`rsGap=N`: at non-PV nodes, skip the full-depth re-search after a reduced fail high if it would add at most N plies.

Elo against master, 95% intervals, pooled. "Replays" leaves out the first run, which was the reason to continue.

| N | 20k nodes, replays | 100k nodes, all | 5+0.05, all |
|---|---|---|---|
| 1 | +2.2 +- 3.0 (17600) | +1.6 +- 3.3 (11000) | -1.2 +- 4.3 (6200) |
| 2 | +2.4 +- 2.8 (19600) | +2.7 +- 3.2 (12000) | +2.9 +- 3.2 (10600) |
| 3 | +5.0 +- 2.7 (21600) | -1.7 +- 4.3 (6400) | -2.6 +- 6.0 (3200) |
| 5 | +4.3 +- 5.7 (4800, first run) | | |

N=2, everything except the run that selected it: **+2.6 +- 1.8 over 42200 games** (z 2.9); 100k nodes and real clock only:
+2.8 +- 2.3 over 22600 games. No single setting excludes zero, and N=2 was preferred to N=3 after seeing the longer games, so this
needs an independent test (done in `../confirm/`: +1.28 +- 1.61, not confirmed). N=3 gains in short searches only, in line with the "(*Scaler)" comment at this step; nothing here was
tested at longer time controls than 5+0.05 or with more than one thread.

Other switches, 20k nodes:

| switch | Elo | games |
|---|---|---|
| skip at any depth if more than 60 above alpha (`rsGap=99 rsMar=60`) | -2.6 +- 4.7 | 7200 |
| skip up to 2 plies if more than 60 above alpha (`rsGap=2 rsMar=60`) | +1.2 +- 3.2 | 15600 |
| skip up to 2 plies at cut nodes only (`rsGap=2 rsCut=1`) | +2.8 +- 5.7 | 4800 |
| no history bonus if the re-search refutes the move (`chBad=0`) | -1.9 +- 3.9 | 10000 |
| penalty instead (`chBad=-1305`) | -0.4 +- 3.9 | 10000 |
| later moves reduced 1 ply less / more after a refuted ttMove (`ttR`) | -0.3 +- 6.0 / +1.7 +- 5.4 | 4400 / 5200 |
| 1/2 ply less / more per refuted late fail high (`rfR`) | -2.3 +- 5.6 / +2.1 +- 5.5 | 4800 / 5200 |
| both, 1 ply more | -0.7 +- 4.4 | 8000 |

Re-searches measured (45573, `run_log.sh`): the fail high holds in 87-93% when the re-search adds 1 ply, 62% when it adds 5 and the
margin is below 6; after 0 / 1 / 2+ refuted late fail highs at the same node 82 / 64 / 41%; after a refuted ttMove 69% instead of 81%.
