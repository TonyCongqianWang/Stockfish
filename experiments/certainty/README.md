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
