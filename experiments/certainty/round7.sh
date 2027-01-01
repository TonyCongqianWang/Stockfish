#!/bin/bash
# round7.sh WORKER(1-8) HALF(a-d) MINUTES: the cautious TT cutoff rule of round 1 (cTtLo=20) alone at 160000 nodes. Needs the round4.sh build.
set -e
E=$(cd "$(dirname "$0")" && pwd); export W=${W:-$HOME/certx}
"$W/sf4/src/stockfish" bench 2>&1 | grep "Nodes searched" | grep -q 2753196 && echo "BUILD OK bench 2753196"
export NEW=$W/sf4/src/stockfish BASE=$W/sf4/src/stockfish CHUNK=${CHUNK:-200}
case $2 in a) S=700;; b) S=710;; c) S=720;; d) S=730;; esac   # c, d replace halves cut short by a container restart
exec python3 "$E/run.py" "R7-$1$2" "cTtLo=20" 160000 "$3" $((S + $1))
