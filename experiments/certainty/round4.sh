#!/bin/bash
# round4.sh WORKER(1-8) HALF(a|b) MINUTES: reversed near-bound rules vs master, 40000 nodes. Needs setup.sh to have run once.
set -e
E=$(cd "$(dirname "$0")" && pwd); export W=${W:-$HOME/certx}
if [ ! -x "$W/sf4/src/stockfish" ]; then
  mkdir -p "$W/sf4"; ( cd "$E/../.."; git archive 288d1d9 | tar x -C "$W/sf4" ); cd "$W/sf4"
  patch -p1 -s < "$E/certainty.patch"; cd src; make -j4 profile-build ARCH=native > ../build.log 2>&1
fi
"$W/sf4/src/stockfish" bench 2>&1 | grep "Nodes searched" | grep -q 2753196 && echo "BUILD OK bench 2753196"
export NEW=$W/sf4/src/stockfish BASE=$W/sf4/src/stockfish
[ "$1" -le 4 ] && O="sNear=-1" || O="cTtRev=20"
[ "$2" = a ] && B=400 || B=410
exec python3 "$E/run.py" "R4-$1$2" "$O" 40000 "$3" $((B + $1))
