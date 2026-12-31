#!/bin/bash
# round5.sh RULE(A|B) WORKER(1-8) HALF(a|b) MINUTES: the clean patch vs plain master, real clock 5+0.05. Needs setup.sh to have run once.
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
[ "$1" = A ] && B=2890225 || B=2298031
build plain "" 2753196; build "rule$1" "rule$1.patch" $B
export NEW=$W/rule$1/src/stockfish BASE=$W/plain/src/stockfish
[ "$3" = a ] && S=500 || S=510
exec python3 "$E/run.py" "R5-$1-$2$3" "" 5+0.05 "$4" $((S + $2))
