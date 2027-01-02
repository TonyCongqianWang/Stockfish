#!/bin/bash
# round10.sh ARM(clock|nodeclock|movetime) WORKER(1-8) BLOCK(0-9) MINUTES: confirm_v3.patch vs plain master. Needs setup.sh to have run once.
#   clock     5+0.05 real time
#   nodeclock time management on, clock counted in nodes: 20 s + 0.2 s at 300 nodes/ms, about the nodes of 5+0.05; speed does not matter
#             (first tried as 10+0.1 at 600 nodes/ms, seeds 3000+: slower machines lost on real time, discarded)
#   movetime  0.1 s per move: no time management, speed matters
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
build plainpgo "" 2753196; build v3 confirm_v3.patch 1895691
export NEW=$W/v3/src/stockfish BASE=$W/plainpgo/src/stockfish CHUNK=${CHUNK:-200}
case $1 in
  clock) L=5+0.05; O=; S=2000;;
  nodeclock) L=20+0.2; O=nodestime=300; S=5000;;
  movetime) L=st=0.1; O=; S=4000;;
  *) echo "unknown arm"; exit 1;;
esac
export BASEOPT=$O
exec python3 "$E/run.py" "R10-$1-$2-$3" "$O" "$L" "$4" $((S + 10 * $2 + $3))
