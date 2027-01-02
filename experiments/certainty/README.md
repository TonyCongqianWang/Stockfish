# Node certainty as one framework

Every lossy decision (LMR, TT cutoff, node result) claims "value is above/below a bound". The claim is
*contested* when an estimate is near the bound and *settled* when it is far from it, on either side.
The offline audit (`audit/`) forks the engine at sampled decisions and re-decides them 4 plies deeper.
One error estimate transfers between decision types (same-depth AUC 0.73-0.80 on types it never saw).

## Engine test, fixed in advance
* Options in `certainty.patch`; defaults reproduce master (bench 2753196). All games at 20000 nodes per move.
* Stage 1: `design.py`, 8 runs x 7 factors, one run per worker. Factor 7 is a dummy, so its effect shows the noise.
  Main effects are aliased with two-factor interactions, so stage 1 only selects.
* Stage 2: the factors with a positive effect of at least 1.5 standard errors are combined and played against master on new seeds.
  Only stage 2 games count. Success = lower 95% limit above 0.
* Then a real-clock match, because fixed nodes ignore speed.

## Round 2, fixed before round 1 results were known
The audit shows depth alone predicts badly whether a finished node's result is right (AUC 0.61 on unseen positions,
0.77 with certainty signals). `design2.py` therefore shifts the *stored TT depth* by certainty.
* 40000 nodes per move. Row 0 is master itself, so it is 0 by definition and not played.
* The best combination predicted by the main effects, together with any round 1 factor that qualified, then plays a
  confirmation on new seeds at 40000 and at 160000 nodes. Only the confirmation counts.
* Round 1 (20000 nodes) cannot reject an idea: changes that scale well may lose at short time control.

## Round 1 result (20000 nodes, 84600 games, `design.py fit results/round1_20k.txt`)
Effects in Elo, all +- 2.8: LMR term -0.6, contested reduced child +1 ply +0.4, settled reduced child -1 ply +1.2,
contested TT cutoff +1 depth **-5.6**, settled TT cutoff -1 depth +0.9, near-miss re-search **-17.4**, dummy +0.2.
No factor reaches the +1.5 SE (about +2.1) needed to qualify, so none goes into the confirmation.

## Are contested errors cheap? No (`audit/regret.py`, `audit/instrument_size.patch`)
Error size measured by re-searching corrected errors against bounds shifted by 10/30/100 (59756 decisions, 1948 errors;
SF_SIZE=1 SF_KM=63488 SF_MIND=4 SF_T=150 SF_LV=1, 100000 nodes). Settled errors are somewhat larger, but expected loss (error rate x size)
is still highest near the bound for LMR, TT cutoffs and fail-low nodes and flat for fail-high nodes.
So the lost Elo of near-bound caution is not explained by those errors being cheap.

## Bundle: is it the search or the networks? (v13 vs v11 search changes on master's network)
1 thread: 20000 nodes -9.7 +- 7.4 (3000 games), 100000 nodes -1.2 +- 10.2 (1200), 160000 nodes -8.7 +- 9.9 (1200, first half).
4 threads, 100000 nodes in total: +1.0 +- 6.5 (3000). Fishtest at 60+0.6: 8 threads +18.7 +- 2.2, 1 thread -8.4 +- 2.4.

## Round 3, fixed in advance: does switching between separately trained networks help by itself?
**CANCELLED before any result was read:** the benefit of switching is already established by others. The plan is kept for the record.

`net_setup.sh`, `nets.sh`. v13 switches between eight networks only from 4 threads up. Here it does so at 1 thread (2048 nodes per
network, 40000 nodes per move) and plays v13 with one single network I, for I = 1..8, the same time for each.
* The mean of the eight results is the gain from diversity, whatever the strength of the single networks. Success = lower 95% limit > 0.
* The result against the best single network says whether it would be useful in practice (selection makes the best one look too good).
* Fixed nodes ignore the cost of changing networks (cache), so a success needs a real-clock match before it means anything for play.

## Round 2 result (40000 nodes, 74400 games, `design2.py fit results/round2_40k.txt`)
Effects in Elo, all +- 2.3: contradicts TT entry -2 plies: -1.3; unexpected node type -1: -0.3; margin < 20 -1: **-5.7**; margin >= 100 +1: +1.0.
No interaction. The best predicted combination is "margin >= 100: +1" alone. It is NOT sent to the confirmation: a gain of about 1 Elo
cannot be confirmed with the games available here. This departs from the plan above, which would have played it.

## Bundle, finished
160000 nodes, 1 thread, both halves: -5.5 +- 6.9 (2400 games).
v13's private per-thread bound table (only from 4 threads up), on vs off, 4 threads, 100000 nodes in total: +13.6 +- 11.2 (994 games);
selects only. Confirmation on a new seed: **+9.3 +- 7.1** (2386 games), so it is a real gain at this short setting.
Not followed up: it is alunwarn's patch and has already passed fishtest at 8 threads, 5+0.05 (6b22df4201de54bfcf119b0f) and
20+0.2 (6b24aaa2356dabb25c64b720), with a much smaller gain (+3.0 and +1.0 Elo).

## Round 4, fixed in advance: the reverse of the near-bound caution (`round4.sh`)
Demanding more near the bound lost about 5.7 Elo in both rounds, once at the TT cutoff and once in the stored depth. Does demanding less gain?
* Rule A `sNear=-1`: a result within 20 of the bound is stored one ply deeper. Rule B `cTtRev=20`: a TT value within 20 of beta may cut off
  with one ply less depth. Each plays master at 40000 nodes, workers 1-4 rule A, 5-8 rule B, on seeds not used before.
* Two rules are tested, so success = lower 97.5% limit (2.24 standard errors) above 0 on all games of a rule. No other selection.
* A success then needs a real-clock match. If both lose or stay near 0, master is at the optimum of this axis and the axis is closed.
* Follow-up, fixed after the first halves (both rules positive) and before the second: if at least one rule passes, the better one alone
  plays master on a real clock, 5+0.05, 1 thread, as a clean patch without options, on all eight workers and new seeds
  (about 20000 games). Success = lower 95% limit above 0 on those games only.
* Result (before worker 7's second half, whose container was restarted): rule A +3.2 +- 1.7 (46800 games), rule B **+4.8 +- 1.9** (37800).
  Both pass. The missing 6000 games would have to score -6 Elo or worse to put B below A, so rule B goes to the real clock now (`round5.sh B`).
  A half cut short by a restart keeps its finished chunks and is continued on a new seed, whatever its score.
* Final, with worker 7's second half: rule B **+4.82 +- 1.76** (43800 games, lower 97.5% limit +2.82). The choice of B stands.

## Round 6, fixed after 11200 real-clock games of round 5 (rule B about -1.3 +- 3.1): is it scaling?
Rule B gained +4.8 at 40000 fixed nodes but not at 5+0.05. Its speed per node costs only 0.5% +- 0.9%. `round6.sh` repeats round 4 at 160000 nodes.
* This explains round 5, it cannot rescue the rule: whatever comes out, the rule needs a real-clock gain to be useful.
* Reading: 95% interval entirely below +4.8 = the gain shrinks with nodes (scaling). Interval that contains +4.8 and lies above 0 = nodes are not the
  cause, look at the clock (time management). Anything else = undecided.

## Round 5 result (real clock 5+0.05, `pool_penta.py results/round5_tc5.txt`): rule B FAILS
-0.6 +- 2.2 Elo (22400 games) against +4.8 +- 1.8 at 40000 fixed nodes; the difference, 5.4 +- 2.8, is not noise. Not for fishtest.
At this clock the engine searches about 126000 nodes per move on average (median 85000; 1990 moves, one test machine), two to three times round 4.
Worker 3's last 1400 games ran on another CPU with rebuilt engines (same build for both sides).

## Round 6 result (160000 nodes, `results/round6_160k.txt`): the gain shrinks
Rule B +1.8 +- 2.3 (22200 games). The interval lies below +4.8, so by the reading above nodes are (part of) the cause. The direct difference to
40000 nodes is 3.1 +- 2.9 (2.1 standard errors), so this is supported, not certain. Real clock minus 160000 nodes: -2.4 +- 3.2, no clear clock effect.

## Round 7, fixed in advance: does caution near the bound get better with more nodes?
The mirror of rule B, `cTtLo=20` (a TT value within 20 of beta needs one ply MORE to cut off), lost 5.6 +- 2.8 at 20000 nodes. `round7.sh` plays it alone
at 160000 nodes on new seeds.
* 95% interval entirely above -5.6 = caution gets better with nodes, as the scaling idea predicts. Otherwise the prediction fails.
* Only if the interval also reaches above 0 is a long time control test worth proposing. It is not a gain unless the lower limit is above 0.

**Round 7 was STOPPED about 40 minutes in, when the work was wound up. No result was read, so the prediction is untested.**

## Conclusion
No rule here is ready for fishtest. The audit's certainty estimate predicts which decisions are wrong, but no way of spending search by it gained
on a real clock. Trusting results near the bound more gains at 40000 nodes and fades with more nodes. Open prediction: the opposite, caution near the
bound (`cTtLo=20`), gets better with more nodes and might pay at long time controls. Evidence for it is indirect.

## Round 8: certainty as a TT cutoff rule, by confirmation instead of distance from the bound (`confirm.patch`, `gap/`)
Whenever a TT entry would cut off but is 1-4 plies too shallow, master searches anyway, so the search itself tells whether the entry was right
(`instrument_gap.patch`, 300 positions, 40000 and 640000 nodes).
* Distance from the bound does not help: far entries are right, but re-searching them costs next to nothing.
* Confirmation does: at depth 13+, short by 2, entries were wrong 2.6% of the time after 3+ confirmations in a row, 10.6% with none. Error weighted by nodes
  falls with search size (16.6% -> 11.1%), rule B's stays (24.8% -> 22.0%).
* Rule: a position whose last 4 stored results had the same bound type may cut off up to 2 plies short (`kStreak=3 kGap=2`), 32768-entry table per thread.
  Nodes to depth 15: -8.1% +- 6.7%; depth 11: -3.9% +- 7.1%.
* Fixed in advance. Pilot: `kStreak=3` vs the same binary with the rule off, 40000 nodes, one machine, about 5000 games. It only detects a clear loss:
  if the 95% interval is entirely below 0 the rule is dropped. It cannot show a gain. Because rule B misled at fixed nodes, the verdict is a real-clock
  match at 5+0.05 on new seeds, success = lower 95% limit above 0.
* Pilot result: 6300 games, pentanomial [38, 703, 1540, 807, 62], +8.4 +- 4.7. Not dropped. By the rule above this is not evidence of a gain on the clock:
  the speed cost (-1.6% +- 0.7%) is not counted at fixed nodes, and rule B's +4.8 here became -0.6.
* Real-clock match, fixed before the first game: `confirm_clean.patch` (rule hard-coded, no options, bench 2028874) vs master, both profile builds, 5+0.05,
  `round8.sh`, seeds 801 and up. All blocks are pooled, whoever plays them, and the verdict is read once, at the end of the block in which the pool
  reaches 20000 games: success = lower 95% limit above 0. No conclusion is drawn from partial totals.
* Prior art: one ply of leniency for fail lows was added in 2024 (b280d2f06, passed STC and LTC). No use of confirmation counts was found.
* Real-clock result: **no gain**. 9600 games, pentanomial [10, 1166, 2524, 1088, 12], -2.7 +- 3.4 (`results/round8_tc5.txt`). Stopped after 6 of about 13 blocks.
  This departs from the rule above (one reading at 20000 games): the remaining games would have had to average +7.0 for success, a chance of about 0.1% if
  the true gain were +2. Stopping early can only turn a success into a failure, so it cannot create a false gain. Block 7 was cut off and not read.
  2 games in block 6 ended in an error (time loss or disconnect; run.py does not keep the text).
* Why the +8.4 disappears: `gap/time_use.py` plays the same 5 moves at 3 s + 0.05 s with both engines. Speed: -2.2% +- 1.8% and, on 300 fresh positions,
  -2.9% +- 1.9%. Time used per move: -5.0% +- 3.2%, but +1.2% +- 3.7% on the fresh positions, so the time management explanation did not repeat.
  Master against itself: no difference; rule B: time -1.5% +- 3.3%, speed +0.3% +- 2.2%. Depth reached: +0.15 and +0.11 (rule B +0.20, also without a gain).
  Left over: the speed cost explains a small part; the rest looks like rule B, a gain at 40000 nodes that is gone at longer searches.
* Where the slowdown comes from (`gap/speed_split.py`, one process on a fixed core, 60 paired runs; "shadow" does all table work but never cuts off, so it
  searches exactly master's tree): table overhead -1.06% +- 0.31%; skipping cheap nodes -1.35% +- 0.36% (the rule's tree needs 1.0% more evaluations per
  node); together -2.41% +- 0.28%. Two builds of master differ by 0.27% +- 0.29%. Only the first part is a real cost, and a cheaper store could remove it.
* Does the 40000-node gain hold at 160000 fixed nodes? Fixed before the first game: `confirm_clean.patch` vs master, seeds 901-904, four blocks of 112 minutes
  (about 6400 games, +-4.2), read once at the end. Lower 95% limit above 0: the gain holds and is lost to speed or time management, so tune those.
  Interval containing 0 and below +8.4: the gain shrinks with nodes, as with rule B. Anything else: undecided.
  Change after block 1 (1200 games, not the 1600 expected): six blocks (seeds 901-906) instead of four, to reach the planned 6400 games. Made because of the
  game rate; block 1's score (+2.6 +- 9.8) was visible at that point. Readings unchanged.
* 160000-node result: 8400 games, pentanomial [7, 907, 2220, 1055, 11], **+6.5 +- 3.7** (`results/round8_160k.txt`). By the reading above the gain holds and
  is lost on the clock (-2.7 +- 3.4 at 5+0.05; difference z = 3.6). The earlier conclusion that it shrinks with nodes like rule B was wrong.
  Next: log time and nodes per move in real-clock games (seed 9110, telemetry only, the score is not read as evidence).
* Telemetry, 400 games at 5+0.05 (`gap/telemetry.py`): with the rule the engine uses -4.6% +- 2.7% time per move in moves 1-10, -1.6% and -2.3% in the next two
  tens although it has more time left (+0.13 s), and +5.2% in moves 31-45. Nodes per move: -6.7%, -4.3%, -5.3% up to move 30. Speed -2.6% +- 0.6%.
  So part of the clock loss is time management: stability is counted in depth, and the rule makes depth cheaper.
* `confirm_v2.patch`: same rule, with (1) a 64 KB table of 16-bit entries instead of 256 KB (overhead -0.3% +- 0.9% against -0.8% +- 0.7% in the same run) and
  (2) `totalTime * 1.05`. The 5% is the measured shortfall, not tuned on games.
* Match fixed before the first game: `confirm_v2.patch` vs master, both profile builds, 5+0.05, seeds 1001 and up, all blocks pooled. Success = lower 95% limit
  above 0 at the end of the block in which the pool reaches 20000 games. Stop early only for futility: if the score is below 0 at 8000 games or later.
  If after the first block time per move in moves 1-30 is still off by more than 3%, correct the 5% once and start again on seeds 1101 and up.
  A success still needs a control, master with `totalTime * 1.05` alone, before the rule gets the credit.
* v2 block 1 telemetry (1600 games): time per move in moves 1-30 -0.9% +- 0.7% (was -3.0% +- 1.4%), within the 3% limit, so the 5% stays and block 1 counts.
* v2 match stopped on request at 4800 games: -3.2 +- 4.7 (`results/round8_v2_tc5.txt`), no verdict. Block 4 was cut off and not read.
* Repeated depths (only on the clock) do not explain the gap: of the confirmations that reach the threshold, 45.7% were no deeper than the stored entry
  with a clock, 44.6% at fixed nodes.

## Round 9: retuning the stability part of time management for the confirmation rule
* Method (`tm/`): `instrument_tm.py` logs every stopping decision and counts the clock in nodes, `walk.py` replays games from the matches with both engines on
  the same positions and clocks, `factors.py` compares the factors at the stopping point.
* 152 games, 4540 paired searches: the rule uses -5.9% nodes in total. Factors: stability (`reduction`) -1.9% +- 0.6%, best move changes -2.4% +- 1.2%,
  effort -0.35% +- 0.10%, falling eval +0.6% +- 0.8%. Iterations since the last best move change: +0.61 +- 0.16, iterations +0.20 +- 0.06.
* Is the extra stability real? 160 other games, both engines run on to 3x the stopping point (4795 paired searches, `tm/calib.py`): the best move still changes
  in 6.4% +- 0.7% (master) and 6.2% +- 0.7% (rule) of them, and about equally often at equal stability. By its own standard the rule's stability is real.
  Independent check, in progress: `tm/judge.py` scores all candidate moves by 800000-node master searches, `tm/tune.py` replays the stopping rule with other
  constants on the logged searches and compares the chosen moves at equal total nodes.
* Offline tuning on those 160 games (loss = expected score lost against the best candidate, 1/1000 per move; 16% more nodes is worth about -0.09 for master):
  shifting or stretching the stability term does nearly nothing at equal nodes (within +-0.06). More weight on best move changes helps the rule
  (2.229 -> 5: -0.160 +- 0.135, 18 settings tried) and less so master (-0.02 to -0.08 +- 0.15).
  Rule against master directly cannot be read from this judge: master judges its own preferences, and the +0.44 it shows would be worth dozens of Elo.
  The repeated-depth phase is the same for both (1.15 iterations, 29% of the nodes).
* Candidate fixed before looking at fresh data: weight 5 instead of 2.229, no stability shift, total scaled by 0.794 to keep the time use equal. Validation on
  games 313-512, not used so far: kept only if the loss at equal nodes is lower there too (point estimate), pooled interval reported.
* Validation on 200 fresh games (5989 paired searches): weight 5 gives -0.001 +- 0.088 at equal nodes, i.e. no gain; the -0.160 above was selection luck.
  The point estimate is below 0 by a hair, so the letter of the rule is met, but it is not a reason to change the constant. Pooled: -0.063 +- 0.080, master
  -0.029 +- 0.074. 10% more nodes: -0.091 +- 0.067. Conclusion: master's stability and change constants also suit the rule; the only thing to correct is the
  total time (v2's 5%).

## Round 10: same move times as master through the dynamic terms (`confirm_v3.patch`)
* The rule does not shorten all moves, it shortens the long ones. Simulated on the logged searches with the rule's 2.5% lower speed (360 games, `tm/match_time.py`):
  time relative to master at the 10/25/50/75/90% quantiles -1/0/-1/-3/-7%. v2's flat 5%: +4/+3/+3/+1/-5%, so the short moves get longer instead.
  Real games agree (`tm/quantiles.py`, moves 1-30, 10/50/90%): v1 +5/0/-7%, v2 +4/0/-3%.
* `tm/fit_time.py` fits the stability range and the best move change weight to master's distribution (quantiles, phases, factor means, total), no games' results
  used. The optimum is flat; chosen: stability from 6.46 instead of 4.96, change weight 2.55 instead of 2.229, no flat factor. Simulated total time +0.8%.
* Check before any match: 600 games at 5+0.05, seed 9120, time quantiles only. The score is not read.
* Two matches once the move times are confirmed (`round10.sh`), v3 vs master, eight workers, two blocks each, read once at the end (about 12800 games, +-3 each):
  `nodeclock` (workers 1-4): time management without speed; `movetime` (workers 5-8): speed without time management.
  Lower 95% limit above 0: the gain survives that part of the clock. Otherwise, with the other arm above 0: that part is where it is lost.
  Both above 0: the earlier clock results were partly bad luck, play 5+0.05 with v3. Neither: no single cause, stop.
* Move time check passed (600 games, v3 against master, moves 1-30): 10/25/50/75/90/95% quantiles +0.9/+0.6/-0.2/-1.9/-0.9/+0.1% (each +- 1.2 to 3.2), mean
  -0.5% +- 1.0%; every game phase within 1%. Speed -2.2% +- 0.6%. The two matches start with this version.
* The main machine plays v3 at 5+0.05 meanwhile (`round10.sh clock 0 1`, seed 2001 and up). It counts towards the 20000-game match at 5+0.05 if that is played;
  on its own it decides nothing. Expected size of the node clock arm after a speed check: about 8000 games (+-3.7), not 12800.
* Node clock arm restarted after 30 minutes: on a slower worker games were lost on real time (worker 1: 14 error lines in 200 games), which punishes the slower
  engine. Seeds 3000+ are discarded unread on all four workers; new setting 20 s + 0.2 s at 300 nodes/ms (same nodes, 2x the real time), seeds 5000+.
* **Round 10 result.** Node clock (time management, no speed loss): **+6.1 +- 3.7**, 8200 games, no errors: success. Fixed time per move (speed loss, no time
  management): **+1.5 +- 2.6**, 17600 games, 30 error lines: no success. By the reading above the gain is lost in speed, and v3's time management keeps it.
  Limits: the two arms differ by 4.6 +- 4.6, just short of 95%. The measured speed loss (-2.4% nodes at equal time, `gap/speed_in_games.py`) should cost about
  2 Elo, so part of the difference may be chance.
* All node-counted tests agree: +8.4 +- 4.7 (40k), +6.5 +- 3.7 (160k), +6.1 +- 3.7 (node clock). v3 at 5+0.05 so far: +2.8 +- 6.1 (3200 games).
  Best guess for v3 on a real clock: about +2. v1 and v2, without matched move times, were at -2.7 +- 3.4 and -3.2 +- 4.7.

## Round 11: faster, clean version on current master (2f36050f9)
* Of 149000 table lookups in 3M nodes 82% were for stored depths below 5, which the table never holds; asking only from depth 5 on removes 83% of the lookups
  and keeps the cutoffs (4506 against 4886 in 6M nodes). Filtering updates by TT hit is useless (88% are hits).
* Speed on current master (`gap/speed_pairs.py`, 60 paired runs, one process): table work without cutoffs -0.05% +- 0.26%; the rule -0.8% +- 0.35%
  (v3 on the old base: -2.2 to -2.4%). Two builds of master: +0.09% +- 0.30%.
* Clean branch `claude/confirmed-tt-cutoffs`, bench 2376022 (master 2565935), pushed after a move time check over 500 games at 5+0.05, seed 9140.
* Move time check on current master (500 games): mean -1.1% +- 1.2%; 10/50/75/90% quantiles +2.1/-2.7/-5.7/-0.1%; game phases within 4%. Slightly less exact
  than on the old base, not refitted. Speed in games -1.5% +- 0.6%. Score of these 500 games: 137 W 105 L 258 D, not meant as evidence (about +-16 Elo).
  Clean branch pushed.
