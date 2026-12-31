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
