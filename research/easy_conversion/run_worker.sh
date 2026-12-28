#!/bin/bash
# Self-contained match worker: builds the patched engine outside the checkout, checks it, plays, prints a summary.
# usage: run_worker.sh PATCH NODES FIRST_OPENING N_OPENINGS POLICY   (each opening = 2 games)
set -e
R=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$R/../.." && pwd); W=$(mktemp -d)
cp -r "$ROOT/src" "$ROOT/scripts" "$W/"; (cd "$W" && patch -s -p1 < "$R/$1")
(cd "$W/src" && rm -f ./*.o stockfish && make -j"$(nproc)" build ARCH=x86-64-avx2 > "$W/build.log" 2>&1) || { tail -20 "$W/build.log"; exit 1; }
B=$(cd "$W/src" && ./stockfish bench 2>&1 | awk '/Nodes searched/{print $4}'); echo "bench $B"; [ "$B" = 2812857 ] || { echo "WRONG BENCH"; exit 1; }
python3 -c "import chess, numpy" 2>/dev/null || pip install -q chess numpy
cd "$R"; echo "cores $(nproc) policy $5 nodes $2 openings $3+$4"
OPENINGS=openings2.json SF_ENGINE="$W/src/stockfish" python3 match2.py "$W/out.json" "$2" "$2" "$3" "$4" "$5"
python3 -c "
import json; from collections import Counter
for p, v in json.load(open('$W/out.json')).items(): print('RESULT', p, 'pairs', len(v), 'pair-score counts', dict(sorted(Counter(v).items())))"
