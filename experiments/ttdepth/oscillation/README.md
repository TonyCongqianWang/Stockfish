# Do refutations at one position keep breaking?

Hypothesis: the child of a late move keeps failing high with one shallow
refutation after another. Master 288d1d9 + `instrument.patch` logs every completed
main search (depth >= 2) of 1 in 16 positions; 60 searches of 4M or 12M nodes.
A "break" is a ttMove that earlier cut at an equal or higher beta and now fails.
"Late" means the parent move was number 9 or later.

| Measurement | Late | Early |
|---|---|---|
| Broken before: next claimed refutation breaks, vs matched control | 10.1% vs 3.1% (x3.23, CI 2.43-4.51) | 17.3% vs 9.1% (x1.91, CI 1.78-2.08) |
| Same, and another move takes over the cutoff | 4.2% vs 1.3% (x3.20) | 3.7% vs 2.1% (x1.75) |
| Fail-high false at depth +6, right after a switch | 18.0% vs 10.9% | 21.1% vs 14.0% |
| Fail-high false at depth +6, break earlier in history | 26.6% vs 17.4% | 29.0% vs 18.9% |

Late false-rate difference adjusted for value - beta: +6.0 points (CI 1.7-10.2, 1400 pairs).
Late positions visited 3+ times: 5.6% have one broken refutation, 0.2% two or more.
Of late fail-highs at depth >= 4, 2.9% have a break in their history.

Order: play.py (logs), a2.py (histories), a5.py, a6.py (persistence, fine matching),
a3.py (selection), ver.py (deep check; engine must print raw internal scores), a4.py.
Paths in the scripts point at the original scratch directory.
