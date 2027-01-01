#!/bin/bash
# round8.sh WORKER(0-8) BLOCK(0-9) MINUTES: confirm_clean.patch vs plain master, real clock 5+0.05. Needs setup.sh to have run once.
# Worker 0 is the main machine. Seeds are 800 + 10*WORKER + BLOCK (the pilot used 800, so worker 0 starts at block 1).
set -e
E=$(cd "$(dirname "$0")" && pwd); export W=${W:-$HOME/certx}
build() { # DIR PATCH BENCH
  if [ ! -x "$W/$1/src/stockfish" ]; then
    mkdir -p "$W/$1"; ( cd "$E/../.."; git archive 288d1d9 | tar x -C "$W/$1" ); cd "$W/$1"
    [ -z "$2" ] || patch -p1 -s < "$E/$2"
    cd src; make -j4 profile-build ARCH=native > ../build.log 2>&1
  fi
  "$W/$1/src/stockfish" bench 2>&1 | grep "Nodes searched" | grep -q "$3" && echo "BUILD OK $1 $3"
}
build plainpgo "" 2753196; build confc confirm_clean.patch 2028874
export NEW=$W/confc/src/stockfish BASE=$W/plainpgo/src/stockfish CHUNK=${CHUNK:-200}
exec python3 "$E/run.py" "R8-$1-$2" "" 5+0.05 "$3" $((800 + 10 * $1 + $2))
