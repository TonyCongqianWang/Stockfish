# Pilot study: preferring "easier to convert" moves when ahead

**Question.** When Stockfish is clearly better, can it give up a few centipawns of objective
eval to pick lines that are easier to convert under time pressure?

## Final conclusion (all experiments)

**No tested search or eval tweak is a confirmed improvement**, in equal-budget play or in converting an advantage with less time.
Confidence intervals are 95%; sections below have details.

| idea | outcome |
|---|---|
| difficulty / risk propagated through node scores | harmful: -27 and -101 Elo (`RhLambda`), -9 and -12 (`RiskAversion`) |
| time by score level | harmful when strong (-29, -57 Elo), no gain when mild |
| MultiPV + stable or "easy" move choice | costs more than it gains |
| refutation history steering reductions (`RhRed` 50) | +1.0 Elo [-2.8, +4.8], 12000 games |
| `ConvertSimplify` 1, leader 20k vs defender 60k nodes | corrected draw rule: 0.0 points +- 1.4, 2800 positions (earlier runs used a faulty rule) |
| `TrapPenalty` 8 | -1.0 Elo [-7.6, +5.7]; conversion -1.1 points [-3.2, +1.0]; conversion figure uses the faulty draw rule |
| pruning harder when winning (`RfCut` 60) | -2.5 Elo [-5.8, +0.8], 10000 games |
| two searches at winning cut nodes, obvious refutations first | -10.9 Elo with two passes; best variant (`OpPlain` 200) -0.2 [-3.5, +3.1], 10000 games |
| losing side's replies searched 1 or 2 plies less (`OpLmr`+`OpAbs`) | screening +4.2 / +3.4; on 6000 new games +0.3 / +0.5; conversion +0.2 points +- 1.4 |
| cost of proving a good-enough score at the root | does not predict conversion beyond eval and material (R2 -0.001 [-0.006, +0.003]) |
| quick check of suspicious TT moves (`TsP`) | best variant: screening +3.5, on 6000 new games 0.0 +- 4.5; checking more moves loses (-7.2 [-12.9, -1.6] at 10% risk) |

What holds up: refuted shallow decisions are predictable from position structure in unseen positions, but weakly (R2 0.16 -> 0.18).
About 14% of nodes go to TT moves that then fail; which ones fail is partly predictable (AUC 0.76), but acting on it gained nothing.
Difficulty not explained by eval, material or a 1M-node search is mostly specific to the node budget; the persistent part is small (correlation 0.07 [0.02, 0.13]).
The three best screening results (+4.2, +3.5, +3.4) all fell to between 0.0 and +0.5 on new openings, so only extension results count.
Scores should not carry difficulty. One-move measures of "cheap" positions mislead: errors accumulate over a game.

Limits: 10k-60k nodes per move, node budgets instead of clocks, one thread. Gains below about 4 Elo or 1.5 conversion
points cannot be excluded. Not tested: training the net on low-node games.

## First pilot (kept as written then)

**Short answer from the pilot.** Not with the simple approaches tried here. The results:

1. Choosing one "easier" move at the root, among moves within 40–60 cp, had **no measurable
   effect** on later conversion (about 3,000 playouts). How much conversion varied between
   candidate moves was exactly what sampling noise predicts.
2. Applying an "easy move" rule at every move through MultiPV is **very costly**. At the same
   node budget, MultiPV-3 alone drops conversion from 0.45 to 0.27. The easiness rules on top
   of it gained nothing measurable (each within ±1.3 points of MultiPV-3, CIs spanning zero).
3. An eval-side **"trade down when ahead" knob** (`ConvertSimplify`) is the only lever with the
   right *shape*: at a mild setting it lowers the loss rate and raises the draw rate under time
   pressure (+2.1 points, not significant). At higher settings it clearly throws away wins
   (−9 points at full strength).

The takeaway: the preference has to act **inside the normal search, at every move, at
near-zero node cost**. It cannot be a root-level filter bolted on through MultiPV.

## Setup

All scripts are in this directory. They drive `src/stockfish` through python-chess (`pip install chess`).

| Step | Script | What it does |
|---|---|---|
| positions | `gen_positions.py` | Stockfish self-play from randomised openings (sampled from shallow MultiPV); keeps the first position after ply 18 with side-to-move eval of +150..+450 cp. **80 positions.** |
| metrics | `metrics.py` | 400k-node MultiPV-6 search; *candidates* are moves within 60 cp of best and ≥ +120. Computes sharpness metrics per candidate (below). 28 positions have ≥ 2 candidates (91 candidates). |
| phase 1 | `playout.py`, `analyse.py` | Plays each candidate out many times. The converting side is a *time-starved* engine (random small node budget per move); the defender is stronger. |
| phase 2 | `policy_play.py`, `analyse_policy.py` | The converting side applies a selection policy at every move, using only free by-products of its own MultiPV-3 search. |
| phase 3 | same, with `ConvertSimplify` | The converting side uses the experimental eval knob (single-PV, same budget). |

"Time pressure" means a node budget, not a clock. Games are adjudicated at ±700 cp for 4 defender
moves, at |eval| ≤ 15 for 10 moves after ply 60, or at 200 plies.

### Sharpness metrics tested (phase 1)

| metric | definition | "easier" if |
|---|---|---|
| `soft` | after move + best reply: expected score (from Stockfish's WDL) when *we* pick a reply by softmax(τ = 60 cp) over the top 8 | high |
| `breadth` | after move + best reply: number of our moves within 50 cp of best | high |
| `gap` | sum of (best − 2nd best) at our next 3 decision points along the PV (only-move density) | low |
| `volatility` | std-dev of the move's score over iterative-deepening depths 5..16 | low |
| `shallow_swing` | abs(depth-4 score − final score) | low |
| `opp_forcing` | opponent checks + captures available after the move | low |
| `opp_breadth` | opponent replies within 50 cp of their best | low |
| `material` | non-pawn material at the end of the PV (simplification) | low |

## Results

### Phase 1: one root choice, then normal play (within-position analysis)

| setting (us vs defender nodes) | games | mean conversion | between-candidate variance | sampling-noise variance |
|---|---|---|---|---|
| hard: 150–800 vs 8k–16k | 1456 | 0.13 | 0.0023 | 0.0060 |
| mild: 300–1200 vs 800–2500 | 2184 | 0.48 | 0.0093 | 0.0093 |
| symmetric: 200–1000 vs 200–1000 | 1456 | 0.75 | 0.0094 | 0.0106 |

In no setting was there more variation between candidate moves than noise explains. Within-position
correlations between each metric and conversion were all |r| ≤ 0.2, and every bootstrap CI but one
spans zero. The exception was `material` in the hard setting (r = −0.21, i.e. *keeping* material
helped), which did not replicate in the other settings. Picking by any metric instead of the top
eval changed conversion by at most ±2.5 points, with CIs covering zero. The "oracle" gain (picking
the best-scoring candidate after the fact) matches selection on noise.

The reading: among near-equal moves, the single choice is drowned out by the ~100 plies that
follow. Also, in 52 of 80 positions only one move stayed within 40–60 cp *and* winning, so a
root-level filter often has nothing to choose from.

### Phase 2: policy at every move, MultiPV-3 at equal budget (us 1000–2500, defender 3000–6000 nodes; 2760 games, paired)

| policy | score | W / D / L % | vs base |
|---|---|---|---|
| base (single PV) | 0.450 | 19 / 52 / 29 | — |
| MultiPV-3, max eval | 0.269 | 7 / 39 / 54 | −0.181 [−0.23, −0.13] |
| MultiPV-3, min opponent forcing moves | 0.262 | 7 / 38 / 55 | −0.007 vs MultiPV |
| MultiPV-3, min score volatility | 0.256 | 7 / 38 / 55 | −0.013 vs MultiPV |
| MultiPV-3, min material at PV end | 0.268 | 7 / 39 / 54 | −0.001 vs MultiPV |

Rules applied only when eval ≥ +150, choosing among moves within 40 cp.

### Phase 3: `ConvertSimplify` eval knob (single PV, same budgets)

| policy | pressure (2208 games) | W / D / L % | full strength 8k–16k both (828 games) | W / D / L % |
|---|---|---|---|---|
| base | 0.475 | 23 / 49 / 28 | 0.836 | 70 / 27 / 3 |
| CS = 1 | +0.021 [−0.015, +0.061] | 23 / 54 / 24 | −0.010 [−0.05, +0.04] | 67 / 32 / 1 |
| CS = 3 | +0.005 [−0.033, +0.042] | 23 / 50 / 27 | −0.034 [−0.08, +0.01] | 63 / 35 / 2 |
| CS = 6 | −0.031 [−0.076, +0.018] | 19 / 50 / 30 | −0.092 [−0.14, −0.05] | 51 / 46 / 2 |

`ConvertSimplify` (in `src/evaluate.cpp`, UCI option, default 0 = off, bench unchanged) works
like this: when |eval| exceeds about 1 pawn, it adds `k * tradedMaterial / 64` in the leader's
favour. Note that Stockfish's `scale_evaluation` already does the *opposite* (eval is amplified
by total material), which slightly discourages trades for the leading side.

The pattern is classic risk aversion: fewer losses, more draws, fewer wins. At k = 1 the pressure
result is mildly positive and the full-strength cost is within noise. It is not significant with
this sample.

## Ideas, ranked by what the pilot suggests

1. **Eval/search-side shaping that is free at every node** (most promising). Variants:
   - the simplification bonus above, but gated on *win probability* rather than raw eval, and
     scaled by phase;
   - a "practical eval": fit P(convert | eval, material, phase, features) on low-node
     self-play (the playout harness here produces exactly that data), and use it to bend the
     eval curve when ahead. This is a "weak-player WDL model", in contrast to Stockfish's
     objective WDL model;
   - penalties for leaving our own king exposed, or for allowing opponent checks, while ahead.
     This is the in-search version of `opp_forcing`.
2. **In-search sharpness signals at near-zero cost.** Count singular extensions and
   double/triple extensions on *our* side in the subtree of each root move (only-move density,
   measured where the search already finds it), or use the `RootMove` score EMA/variance
   (`averageScore`, `meanSquaredScore`) and node share (`effort`). Use them for a tie-break
   between root moves whose bounds are close. Unlike MultiPV, this needs a cheap way to get
   near-exact scores for the 2nd–3rd moves, e.g. a reduced-depth verification search for only
   the runner-up at the end of each iteration.
3. **Soft-max backup at our nodes** (expected value under our own noisy play). This is the
   principled model, but it fights alpha-beta and costs a lot; only worth it as a root-only,
   shallow layer.
4. **Root-level filters through MultiPV** (what phases 1–2 tested): not recommended. The
   choice rarely exists, has little effect, and MultiPV is too expensive at short time controls.

## Caveats

- A node-limited Stockfish is a poor proxy for a human in time trouble. Humans fail mainly on
  long forcing tactics and king safety, which this proxy handles well even at 500 nodes. Using a
  human-like move model (e.g. Maia-style) as "us" would be the most important change to the
  method.
- The samples are small: 80 positions in total, 28 with real choices. The positions come from
  Stockfish self-play, not real games.
- The seeds use Python's per-process `hash()`. Runs are paired within a run but not reproducible
  across runs (e.g. base = 0.450 vs 0.475 in two runs of the same setup).

## Reproduce

```bash
cd src && make -j build ARCH=x86-64-avx2 && cd ../research/easy_conversion
pip install chess numpy
python3 gen_positions.py 0 160      # then merge more seed ranges if desired
python3 metrics.py
python3 playout.py mild 24 && python3 analyse.py mild
python3 policy_play.py 8                                  # phase 2
python3 policy_play.py 8 base,cs1,cs3,cs6 pressure2       # phase 3
python3 analyse_policy.py policy_results_pressure2.json
```

## Follow-up: in-search instrumentation (traps, singular extensions)

`instrument_traps_se.patch` is a temporary debug patch to `src/search.cpp`; it is not applied
in the committed tree. Raw `dbg_print` output:
`instrument_bench.txt` (bench, depth 13) and `instrument_winning.txt` (the 80 positions, depth 15).

- **Trap** = a reduced (LMR) move fails high at reduced depth, then fails low at full depth
  ("looks good shallow, loses deep"). 14–24% of re-searched LMR fail-highs are traps.
  About 1% of nodes (depth ≥ 3) contain at least one. They are mostly quiet moves: only 7–8%
  are captures, 14–17% checks. Rates barely depend on the root score or on the side to move.
- **SE on recapture hash moves**: singular in only 54–59% of tests; *multi-cut* in 35–36%
  (the whole node is pruned). The cheap test `staticEval < singularBeta − 150` covers 26–35%
  of recapture tests and predicts singular 80% of the time (95% of those get extension ≥ 2).
  The skippable excluded searches cost about 5 nodes each, ≤ 0.7% of all nodes.

### Per-root-move trap counts

`instrument_rootmove_traps.patch` (apply to `src/`, build, pass the binary to `trap_rootmoves.py`)
makes each search print, for every root move, the traps found in its subtree, split into root-side
nodes ("us") and opponent nodes ("them"), plus the number of re-searched LMR moves and the nodes
spent. It was run on the 28 positions with real choices (MultiPV 6, 1M and 3M nodes).
`analyse_traps.py` gives the output in `trap_rootmoves_results.txt`.

- **Stable and discriminating:** trap density per 1000 nodes correlates r ≈ 0.7 between the 1M
  and 3M runs (within-position). 20–35% of its variance is *between moves of the same position*.
- **New information:** within-position |r| ≤ 0.24 with every earlier sharpness metric.
- **Not shown to predict conversion:** of 25 feature × setting cells, only "net traps"
  (us − them) in the mild setting excludes zero (r = −0.30, and −0.24 with mild + symmetric
  pooled), in the expected direction. About 1–2 such hits are expected by chance.
  Picking the move with the fewest traps for us gains nothing under pressure and costs 7 points
  at full strength.
- As in phase 1, a single root choice is a weak test: between-candidate outcome variance is
  near the noise level. The trap signal should be tested as an every-move, in-search penalty
  (phase 3 style).

## Follow-up: conditional MultiPV + stability-based root choice

Idea: when clearly ahead, run MultiPV at the same node budget, accepting lower depth, and play
the most *stable* move within 30 cp instead of the top one. Stability = the share of completed
depths in which the move was ranked #1, with low score volatility as tie-break; this is the same
kind of signal time management uses. Positions: `positions_levels.json` (352 positions, 90 per
side-to-move eval bucket 0–100 / 100–250 / 250–500 / 500–1000 cp; `gen_positions_levels.py`).

**Cost** (`exp_stability_cost.py`, `stability_cost_results.txt`): each chosen move is scored by
a 1M-node search of the resulting position. In Stockfish's own WDL expected score, MultiPV is
essentially free from +250 cp up (extra loss ≤ 0.006), because the model already says
≈ 100% there. In cp it is not free: at +500..+1000 and 10k nodes, MultiPV-2/3 loses 46–56 cp
per move against 18 for single PV, and ≥ 100 cp errors rise from 6% to 11–15%. The stability
pick is no consistently better than the top-line pick in this offline measure.

**Benefit** (`exp_stability_play.py`, `stability_play_results.txt`): every-move playouts from
262 positions (start eval ≥ +100), 4 games × 4 policies, paired. The converting side has
2k–5k nodes per move, the defender 6k–12k. MultiPV is switched on only when our previous eval
was ≥ +250 (that happened on ~60% of our moves).

| start eval | base | cMPV-2 top | cMPV-2 stable | cMPV-3 stable | stable vs top (MPV-2) |
|---|---|---|---|---|---|
| all ≥ 100 | 0.760 | −0.051 | −0.040 | −0.071 | +0.011 [−0.005, +0.026] |
| 100–250 | 0.529 | −0.017 | −0.014 | −0.028 | +0.003 |
| 250–500 | 0.844 | **−0.129** | −0.092 | −0.143 | **+0.037 [+0.004, +0.071]** |
| 500–1000 | 0.921 | −0.003 | −0.011 | −0.038 | −0.008 |

- **The stability preference itself helps a little:** at +250..+500 it recovers about 30% of
  what MultiPV costs (+3.7 points, CI just excluding zero); elsewhere it is neutral.
- **The lower depth is not affordable where it matters:** +250..+500 is exactly where
  Stockfish's WDL says "already won" but a time-starved converter only scores 0.84, and
  MultiPV-2 costs 13 points there. Only at ≥ +500 is MultiPV free, and there nothing is left
  to gain (0.92).
- To pay off, the stability information must come without MultiPV, e.g. from the single-PV
  iteration history plus one cheap verification of the previously stable best move.

## Change of yardstick: equal-budget engine matches

The target is an engine patch, so Stockfish's WDL model *is* the right yardstick. The playouts
above (a node-starved side against a stronger defender) describe that handicap, not engine play,
and are weak evidence for a patch. The earlier remarks about human players and about the WDL model
hiding a "zone where games are thrown away" should be read in that light.

`exp_match.py` / `analyse_match.py` play patched vs base at equal nodes, both sides of each
position, starting from evals 0..+250 cp. Variants: stability preference from single-PV history
(`stab_trust`, `stab_verify`), `TrapPenalty` (UCI option, default 0, bench unchanged), and
`RiskAversion` / `PlayerNoise` (`risk_aversion.patch`, not applied to `src/`; build it and pass
the binary through `SF_ENGINE`). `exp_round2.py` is the handicapped version of this test; it was
stopped before finishing and has no results.

**Results at 10k nodes** (`match_10k_results.txt`, 1440 games each, by role in `followup_results.txt`):

| variant | Elo vs base [95% CI] |
|---|---|
| TrapPenalty 8 | +4.3 [-3.4, +12.1] |
| ConvertSimplify 1 | +1.0 [-8.2, +10.6] |
| stab_trust | -3.9 [-9.7, +2.2] |
| TrapPenalty 20 | -4.6 [-13.3, +3.9] |
| RiskAversion 100 | -8.7 [-16.7, -0.5] |
| RiskAversion 200 | -12.3 [-20.5, -4.1] |
| stab_verify | -15.0 [-23.2, -6.8] |

No variant is a demonstrated gain. The base-vs-base control is exactly 0 by construction: both games
of a pair use the same seed, so they are the same game with roles swapped. It shows the harness
is symmetric but says nothing about noise. 180 distinct start positions only.

## Endgame type at equal eval

`exp_endgame.py` / `analyse_endgame.py`: random king+pawn skeletons, one piece each (Q/R/B/N),
leader a pawn up, eval +50..+400 (300k nodes), played out with equal budgets.
At 1k nodes (`endgame_1k_results.txt`, 494 positions x 3 games), queen endgames do **not** convert
worse than rook endgames of the same eval (+0.032 [-0.011, +0.076]); bishop endgames convert
better (+0.085 [+0.047, +0.124]). Only 70 queen positions, all from random placements.
`endgame_swap.py` swaps the piece type on identical skeletons: queen evals are not lower than rook
evals. (The generator finds fewer queen positions, but that comes from its no-captures/no-checks filter.)
At 15k nodes (`endgame_15k_results.txt`, 1 game each) queen endgames score 0.743 vs 0.795 for rook
(same-eval difference -0.051 [-0.124, +0.015]). Gain from 1k to 15k nodes: Q +0.081, B +0.103,
N +0.150, R +0.165; Q minus R -0.084 [-0.163, -0.002]. So queen endgames look, if anything, more
drawish at a given eval, but *less* helped by extra nodes; rook endgames are the budget-hungry ones.
Both sides change budget together here, so this is not yet "leader short of time vs full defender".

## Generic signals instead of endgame types

Hardcoding endgame types is not wanted, so `exp_generic.py` / `analyse_generic.py` ask whether
type-free signals from one 20k-node search predict what a time-starved leader (1k nodes vs a
15k-node defender, 494 positions x 3 games) scores at equal eval. Output: `generic_results.txt`.

- None of depth reached, eval error, volatility, drift or best-move changes shows an effect; all
  are within about +-0.02 per SD. Less material is marginally better for the leader
  (-0.012 per SD of material [-0.024, -0.001]), one borderline hit out of six signals.
- Out of sample, neither generic signals nor endgame type improve on eval alone (R2 0.06-0.07).
- Endgame type differences seen with equal budgets (bishops easier) do not hold up here:
  Q 0.467, R 0.468, B 0.492, N 0.465.
- `ceiling.py` gives the W/D/L split and how much of the variance is predictable at all.

## Milder handicap at several budgets

1k nodes is far too low and 15x far too harsh, so `exp_levels.py` / `analyse_levels.py` repeat the
test with a fixed 3x handicap at leader budgets 5k, 20k and 80k, on the 354 positions with eval
< +250. New type-free signal: *decision loss*, the expected score (and cp) that a cold 5k/20k-node
search gives away at the leader's first 6 decisions along a strong line, judged by 200k-node
searches.

Results at 5k and 20k (`levels_results.txt`, `material_results.txt`):

- Decision loss points the expected way but adds nothing out of sample (R2 0.098 -> 0.099 at 5k,
  0.340 -> 0.335 at 20k). The other search signals do not help either.
- "Less material converts better" is significant at both budgets, but it is piece type, not
  material as such: with type held fixed, pawn count has no effect.
- At 20k, queen endgames score 0.098 [0.050, 0.147] below rook endgames at equal eval; at 5k they do
  not differ. At 5k bishop (+0.075) and knight (+0.037) endgames score higher than rook; at 20k
  they do not. This revises the 1k-node finding that queen endgames are not harder.

80k vs 240k (354 positions x 2 games, W/D/L 50/50/0%; `queen_gap_results.txt`):

- Decision loss and the other search signals again add nothing out of sample (eval 0.378, with
  decision loss 0.372, with the others 0.376). Decision loss is dropped.
- Queen minus rook at equal eval: -0.005 at 5k, -0.098 at 20k, -0.034 [-0.094, +0.019] at 80k. The
  change from 20k to 80k is +0.064 [-0.004, +0.133], so it is suggestive, not established, that
  queen endgames are costly to convert rather than misjudged. The centipawn scale does not explain it.
- The bishop-rook difference jumps around (+0.075, -0.002, +0.060), so single-level type effects of
  this size should not be trusted without more positions (only 50 here have queens).

## Refuted decisions: is difficulty predictable, and what is it good for?

`log_refutations.patch` logs each node where a shallower TT lower bound (>= beta) is re-searched
deeper: did the hash move hold, and how much was lost. 3.2M events, 120 positions, 1M nodes each.

- `analyse_refute.py` (`refute_results.txt`): replayed online and scored only on unseen positions, history
  tables keyed by pawns, pieces, material and moves add ~0.02 R2 (0.163 -> 0.182) to a baseline that
  knows depths, margins and move history. Shuffled keys and a per-search average add almost nothing,
  so the signal is real and structural, but small.
- `analyse_shortcut.py` (`shortcut_results.txt`): the small ProbCut shortcut (fixed margin 404) ignores the two
  strongest reliability signals: hash move is a capture (worth ~265 margin units) and its main history.

`leads.patch` adds options for both leads (A: `ScBase`/`ScCap`/`ScHist` shortcut margin; B: `RhLambda`, refutation
history subtracted from node values). `match2.py` plays them from 3005 distinct openings
(`gen_openings.py`). Results at 10k nodes (lead_B.json, lead_A.json):

| test | games | Elo vs base [95% CI] |
|---|---|---|
| RhLambda 30 / 100 (difficulty subtracted from node values) | 500 each | -27 [-47, -8] / -101 [-122, -81] |
| ScCap 250 / + ScHist 180 / + ScBase 450 | 1600 each | +1 / +1 / +1 (each about +-10) |
| ScBase 300 (untargeted control) | 1600 | +5 [-5, +16] |

Putting difficulty into the *scores* hurts, more with a stronger dose. The better-informed shortcut shows no visible
gain at this precision. Next: use the information to steer effort instead (`match_tm.py`: node bank spent
by score level; `RhRed`: refutation history in reductions).

**Steering effort instead of scores** (lead_C.json, lead_D.json):

| test | games | Elo [95% CI] |
|---|---|---|
| node bank: even spending (control) | 1400 | -4 [-15, +8] |
| node bank: more near +-1 pawn, less when decided (`slope` / `cut200`) | 1400 each | -4 [-15, +7] / -7 [-19, +4] |
| node bank: reversed (used 6% fewer nodes) | 1400 | -21 [-32, -9] |
| refutation history in reductions, `RhRed` 50 / 200 / -50 / -200 | 1000 each | +4 / -6 / -1 / -10 (+-13) |

No gain from either. `exp_value_time.py` / `analyse_value_time.py` therefore measure directly, at self-play
positions, how much expected score a 4x longer search gains and which signals predict it.

**Value of extra thinking** (`value_time_results.txt`, 13382 self-play positions, 5k vs 20k nodes, both moves judged by 300k
searches): mean gain 0.0079 expected score per move. Share of the total gain found in the best third of positions:
score level 68% [62, 75], phase 49%, simple versions of the time manager's own signals (best-move changes, falling
score) 44% [38, 51], random 33%. Gain is near zero at |score| <= 6 cp and >= 232 cp. Caveat: gain is measured on the
same WDL curve that defines "open", so it needs confirmation in games.

The earlier score-level rules had no effect, possibly because cheap positions come late, when saved time can no longer be
used. `match_tm.py` therefore gets rules that spend ahead (`open`, `open_strong`: spend ~ value^0.6 with value from
`win_rate_params`) and an untargeted control (`front1.5`). 

Result (`lead_E.json`, 2000 games each, fresh openings): `open` -29 [-39, -20], `open_strong` -57 [-67, -48],
`front1.5` 0 [-10, +10]. **The lead is refuted.** The one-move value measurement is misleading: a slip at a decided score looks
free on the saturated WDL curve, but slips accumulate over a game. Follow-up: play fast (0.3x nodes) in a single situation
(clearly winning / dead equal / clearly losing) to locate the cost.

Result (`lead_F.json`, 1800 games each; every rule saves about 4% of all nodes):

| fast (0.3x) only when | Elo [95% CI] |
|---|---|
| clearly winning (>= +2.3) | -8 [-18, +2] |
| about 0.00 | -13 [-23, -2] |
| clearly losing (<= -2.3) | -11 [-21, 0] |

The three do not differ measurably. Speed is not free in any of them, and winning positions are not special. Time allocation by
score level is closed as a lead. Last step: `confirm.json` retests the three search variants that came out mildly positive
(TrapPenalty 8, ScBase 300, RhRed 50) on openings they have not seen, 4000 games each. Only this run counts as evidence, since
the variants were picked for their first results.

Retest (`confirm.json`, 4000 games each, 10k nodes): RhRed 50 +3.6 [-3.0, +10.2], ScBase 300 +1.5 [-5.0, +8.0],
TrapPenalty 8 -1.0 [-7.6, +5.7]. None is confirmed; TrapPenalty and ScBase are dropped. RhRed 50 gets one final run
(`final_rhred.json`): 12000 games on 6000 new openings (`openings2.json`). Criterion fixed in advance: it is a lead only if
the 95% CI of that run alone excludes zero.

**Final run** (`final_rhred.json`, 12000 games): RhRed 50 +1.0 [-2.8, +4.8]. It fails the criterion fixed in advance, so it is not
a lead. Remaining gap: these variants were only tested at equal budgets. `exp_convert.py` tests conversion directly: the side
ahead by 1.2-2.5 pawns plays the variant with 20k nodes against base with 60k, paired with base on the same positions.

**Invalid control, being rerun.** The first conversion run showed all three variants losing 17-20 points to base. That was a bug:
for policy `base`, `match2.game` gave both sides the same engine process, so the 20k leader reused the hash table of the 60k
defender. Fixed; the invalid games are kept in `convert_invalid_control.json`. The variants' own games were not affected, nor
were the earlier `match2.py` runs, which never played policy `base`.

**Conversion with less time, corrected** (`convert_results.json`, 1216 positions, leader 20k vs defender 60k; unmodified leader
scores 0.657):

| variant | change in leader's score |
|---|---|
| ConvertSimplify 1 | +0.019 [-0.001, +0.040] |
| RhRed 50 | +0.009 [-0.013, +0.030] |
| TrapPenalty 8 | -0.011 [-0.032, +0.010] |

ConvertSimplify is repeated alone on 2800 new positions (`convert2_*.json`). Criterion fixed in advance: the 95% CI of the new
positions alone must exclude zero.

**Replication** (`convert2_a.json`, `convert2_b.json`, 2800 new positions): ConvertSimplify 1 changes the leader's score by
+0.003 [-0.011, +0.017]. It fails the criterion fixed in advance; the first +0.019 was mostly luck. Experiments stop here.

## Two-pass search at high-eval cut nodes

`twopass.patch` (options `Op*`): at a cut node with eval >= beta + `OpEval`, search the node first with the opponent's quiet moves
facing a much stricter futility margin (`OpMargin`). Only the opponent is weakened, so a refutation found is real; a fail high is
optimistic and is verified by a normal search (`OpAccept` 0), or accepted, optionally with a raised window (`OpShift`) and lower
depth (`OpRed`). `OpPlain` applies the stricter margin directly at such all nodes. `OpAbs` limits it to winning positions.

Bench counts (depth 13): with eval >= beta + 150 the quick pass finds a refutation at only 1.9% of 28905 nodes, and of 18911
passes that were verified only 0.7% failed. So "refutations first" has little to find there, and verification is mostly wasted.

Matches: 40k nodes per move, `run_worker.sh`, one variant per machine, same 2000 openings.

Round 1 (4000 games each, 40k nodes, 95% CI):

| variant | Elo |
|---|---|
| `OpDepth=6` two passes | -10.9 [-16.2, -5.6] |
| `OpDepth=6+OpAccept=1` first pass only | -2.1 [-7.3, +3.1] |
| `OpDepth=6+OpRed=2+OpShift=150+OpAccept=1` shifted window | -14.3 [-19.6, -8.9] |
| `OpPlain=200` direct pruning | -0.3 [-5.5, +4.9] |
| `OpPlain=200+OpAbs=200` direct, only when winning | -1.8 [-7.2, +3.6] |
| `OpDepth=6+OpAccept=1+OpMargin=500` first pass only, stricter (2800 games, stopped at the time limit) | -5.2 [-11.4, +1.0] |

Round 2 (`twopass2.patch`, adds `OpMaxEval`, `OpNoTT`, negative `OpPlain`). With eval below beta the quick pass finds a refutation
at 30% of nodes (2308 of 7628) instead of 2%. Bench node counts are only a rough guide: `OpPlain` -100 and +100 both shrink the tree.

`convert3_*.json`: conversion test (20k vs 60k nodes) of the two winning-only variants on the 2800 `convert2` positions, reusing the
base games as control (24 of 24 replayed control games were identical). Run in progress; the files hold only the control until it ends.

Round 2 results so far (40k nodes):

| variant | games | Elo |
|---|---|---|
| `OpPlain=200`, extension on openings 2000-3499 | 3000 | +0.6 [-5.5, +6.7] |
| `OpDepth=6+OpEval=-3000+OpMaxEval=0` two passes where eval < beta | 4000 | -2.7 [-7.9, +2.5] |
| `OpPlain=200`, extension on openings 3500-4999 | 3000 | -0.9 [-6.9, +5.1] |
| **`OpPlain=200`, all three runs pooled** | **10000** | **-0.2 [-3.5, +3.1]** |
| `OpPlain=200+OpEval=0` | 4000 | -3.6 [-9.0, +1.7] |
| `OpDepth=6+OpEval=-3000+OpNoTT=1+OpMargin=500` two passes without hash move | 4000 | -7.4 [-12.7, -2.1] |
| `OpDepth=6+OpEval=-3000+OpNoTT=1+OpRed=2` same, first pass 2 plies shallower | 4000 | -3.9 [-9.2, +1.4] |
| `OpDepth=6+OpShift=100+OpAccept=1` shifted window, full depth | 4000 | -13.6 [-18.9, -8.4] |

Round 3 (`twopass3.patch`): no extra searches. `RfCut` shrinks the reverse futility margin by that percentage where beta >= `RfAbs`
(200), so whole subtrees are cut sooner when winning; `OpLmr` reduces the far-behind side's quiet replies more instead of pruning them.
Rule: a variant that screens above -1 Elo is extended to 10000 games on openings not used before.

Conversion test (`convert3_*.json`, 2800 positions, 20k vs 60k nodes, change in leader's score):
`OpDepth=6+OpAccept=1+OpAbs=200` -0.014 [-0.028, 0.000]; `OpPlain=200+OpAbs=200` -0.005 [-0.019, +0.009]. No sign of cheaper wins.
`convert4_*.json`: the same for `RfCut=30` and `OpLmr=1024+OpAbs=200`; only the control until that run ends.

## Handicapped second pass: finding the simpler win

Idea: once a win is found, search again with the *leader* limited to its first few moves per node (`HcMoves`) and the defender at
full strength or deeper (`HcDef`). Weakening only the leader means a win that survives is real and reachable with obvious moves.
The second pass would then prefer a root move that survives, even at a lower eval.

Gate before building it (`exp_handicap.py`, `analyse_handicap.py`, `handicap.patch`): does the handicapped score predict conversion
beyond eval, material and pawns? Outcomes are the mean of 4 games already played on each of the 2800 `convert2` positions.

Result (`handicap_results.txt`): **gate failed.** On top of eval and material (out-of-sample R2 0.259) the handicapped score adds
+0.002 to +0.004, all intervals include zero and a shuffled control adds +0.002. The residual trend is small and has the *wrong* sign: positions
that lose least under the handicap ("simple" wins) convert 1-2 points worse than predicted. The move-limited second pass is not built.

Round 3 so far (4000 games): `RfCut=60` -0.8 [-6.0, +4.4]; `OpLmr=1024+OpAbs=200` +4.2 [-1.0, +9.4]. Both are being extended.

Second mechanism, same gate (`optimistic_opponent.patch`, `optimistic_results.txt` when done): refutation history lowers node values at the
*leader's* nodes only (`RhLambda`, 0..80 per node), so the opponent is optimistic exactly where our moves tend to be refuted.

`optimistic_results.txt`: the optimistic-opponent score also adds nothing (R2 +0.001 to +0.002, intervals include zero). Gate failed.
Round 3, 4000 games each: `RfCut=30` -4.7 [-10.0, +0.6]; `RfCut=30+RfAbs=-3000` -3.0 [-8.3, +2.2]; `OpLmr=1024` -2.6 [-7.9, +2.7];
`OpPlain=-100` -0.5 [-5.7, +4.7]; `OpDepth=6+OpRed=2+OpAccept=1` -7.3 [-12.6, -2.0]. Round 2, last: `OpEval=-3000+OpMaxEval=0+OpMargin=500` -4.5 [-9.7, +0.7].

## Correction: draw rule bug in all game scripts

Games ended through `outcome(claim_draw=True)`, which also reports a draw when the side to move merely has a legal move that would
repeat a third time. `check_draw_rule.py` replays with the correct rule: 2% of equal-budget match games were scored wrongly (small
dilution), but **12% of the 20k-vs-60k conversion games**, mostly wins cut off as draws at a median of +3.4. All conversion results above
(`convert*`, the outcomes used by both gates, and earlier handicapped playouts) are therefore blurred and are being redone where they
matter. Also new: queen or rook against a bare king counts as won, since low-node searches can shuffle it into the 50-move rule.

## Move ordering and "good enough" at the root (`order_proof.patch`)

Test 1 (`exp_order.py`): share of all nodes spent on moves tried before the cutoff move, i.e. the ceiling for better ordering.

| nodes per search | total | no TT move | TT move failed | excluded-move search |
|---|---|---|---|---|
| 40k (400 positions) | 23.8% | 9.0% | 13.2% | 1.6% |
| 400k (80 positions) | 30.8% | 9.0% | 19.1% | 2.7% |

Nodes where the TT move fails but a later move cuts are under 2% of cutoffs, yet cost the most.

Test 2 (`exp_goodenough.py`, `exp_proof.py`): does the cost of proving "+3.5 or more" with a null-window root search predict conversion?
(Test 2 running.)

Where the pre-cutoff nodes go (`analyse_order.py`, `order_results.txt`, 80 searches of 400k nodes, 1/16 of nodes sampled):

- TT move failed: **75% is the TT move itself**, 22% later quiets, 3% captures. So this is about a stale TT move, not about ordering the rest
  (about 14% of all nodes: 75% of 19.1%).
- Cost hardly depends on move type (relative cost 0.6-1.3) while the chance to cut falls from about 0.6 for the first move to 0.05 for later
  ones. Ordering by chance / cost would therefore rarely change the order at move-type level; not pursued.

`OpLmr=1024+OpAbs=200`, extension on openings 2000-3499: +1.2 [-4.9, +7.3], 3000 games.

### Suspicious TT moves (`suspicion.patch`)

`analyse_suspicion.py` (`suspicion_results.txt`): for re-searched TT moves at depth >= 5, a linear score of facts known before the search
(margin, depth gap, capture, history, cut node, check) has cross-validated AUC 0.757. The 12% with predicted risk above 20% are refuted
28% of the time (average 9.7%) and hold 36% of all refutations. Engine: such a move first gets a search `TsRed` plies shallower; if that
fails low, the full search is skipped. `TsP` = risk threshold in permille; `TsP=1` checks every TT move (control for targeting).

`RfCut=60`, extension on openings 2000-3499: -4.5 [-10.5, +1.5], 3000 games; pooled 7000 games -2.4 [-6.3, +1.6].
`RfCut=60`, last 3000: -2.7 [-8.8, +3.5]; **all 10000: -2.5 [-5.8, +0.8]**.
`OpLmr=1024+OpAbs=200`, last 3000: -0.6 [-6.5, +5.4]; new games only (6000) +0.3 [-3.9, +4.5]; **all 10000: +1.8 [-1.4, +5.1]**.
`OpLmr=2048+OpAbs=200`, screening on the same openings 0-1999: +3.4 [-1.8, +8.6]; extended on openings 2000-4999.

### Test 2 result (`proof_results.txt`)

1504 positions at +2.5 to +5.5, leader 5k vs defender 60k nodes, 2 games each, mean leader score 0.721. On top of eval, material and
pawns (out-of-sample R2 0.19), the cost of proving +3.5 adds -0.001 [-0.006, +0.003]; +2.5 adds +0.006 [-0.002, +0.014]; ordering
waste and rank +0.006 [-0.004, +0.015]. "All features" reaches +0.012 [+0.002, +0.023] with boosted trees but -0.005 with a linear
model, so it is not trusted. **A cheap proof does not mean an easier win.** The two games per position correlate at 0.30, so much of the
real difference between positions is still unexplained; `exp_deep.py` checks whether a deeper search explains it.

**Difficulty is real and not just eval error** (`deep_results.txt`, `board_results.txt`). From the correlation between the two games per position, up to
0.46 [0.40, 0.51] of the variance is position-specific. Eval and material reach 0.19-0.21, and a 1M-node search lifts that only to 0.20-0.22.
Caveat: the two games start alike, so part of the shared variance may be repeated lines of play rather than difficulty.
`board_results.txt` tests plain board features on top.

### Conversion replay with the corrected draw rule (2800 `convert2` positions, 20k vs 60k nodes)

| variant | half a | half b | both |
|---|---|---|---|
| base leader score | 0.689 | 0.704 | 0.697 |
| `ConvertSimplify=1` | +0.006 [-0.014, +0.026] | -0.006 [-0.026, +0.014] | 0.000 +- 0.014 |
| `OpLmr=1024+OpAbs=200` | +0.004 [-0.016, +0.024] | 0.000 [-0.021, +0.021] | +0.002 +- 0.014 |

Quick check of suspicious TT moves, 4000 games each: `TsP=200` -1.3 [-6.8, +4.1]; `TsP=1` (control, all TT moves) -5.1 [-10.5, +0.3].
`TsP=300+TsRed=2` +3.5 [-2.2, +9.1]; `TsP=200+TsRed=2` +0.3 [-5.1, +5.7]. Both extended on openings 2000-4999; `TsP=300` and `TsP=400+TsRed=2` screened next.
`OpLmr=2048+OpAbs=200`, extension on openings 2000-3499: +1.2 [-5.3, +7.6], 3000 games.

**Most of that "hidden difficulty" does not persist** (`repeat_results.txt`; same positions replayed at 10k vs 120k nodes, one game each, leader scores 0.848).
After removing eval, material and the 1M-node score, two games at the same budget still correlate 0.18 [0.13, 0.24], but a 5k game and a 10k game only
0.07 [0.02, 0.13]. So the 0.46 ceiling above overstates what is learnable: well over half of the unexplained part is specific to the budget (repeated lines or
mistakes). Part of the drop may come from the higher score at 10k, which leaves less variation. A small persistent part remains, bounded away from zero.
`OpLmr=2048+OpAbs=200`, last 3000: -0.1 [-6.3, +6.1]; new games only (6000) +0.5 +- 4.5; all 10000: +1.7 +- 3.4. Dropped, like the one-ply version.
`TsP=300+TsRed=2`, extension on openings 3500-4999: +2.0 [-4.4, +8.4], 3000 games.
`TsP=300+TsRed=2`, openings 2000-3499: -2.1 [-8.5, +4.3]; new games only (6000) 0.0 +- 4.5; all 10000: +1.4 +- 3.5. Dropped.
`TsP=200+TsRed=2`, extension on openings 2000-3499: -8.7 [-15.0, -2.4], 3000 games.

### All results for the TT-move check (equal nodes, 40k)

| variant | screening, 4000 games | new openings, 6000 games | all |
|---|---|---|---|
| `TsP=1` (all TT moves, control) | -5.1 [-10.5, +0.3] | | |
| `TsP=100` | -7.2 [-12.9, -1.6] | | |
| `TsP=200` | -1.3 [-6.8, +4.1] | | |
| `TsP=300` | -1.0 [-6.3, +4.4] | | |
| `TsP=200+TsRed=2` | +0.3 [-5.1, +5.7] | -4.1 +- 4.5 | -2.3 +- 3.4 |
| `TsP=300+TsRed=2` | +3.5 [-2.2, +9.1] | 0.0 +- 4.5 | +1.4 +- 3.5 |
| `TsP=400+TsRed=2` | -4.3 [-9.8, +1.1] | | |
