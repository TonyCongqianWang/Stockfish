#!/bin/bash
# Build the certainty-knob engine (defaults == master), fastchess and the opening book into $W.
set -e
R=$(cd "$(dirname "$0")/../.." && pwd); W=${W:-$HOME/certx}; mkdir -p "$W/sf"
( cd "$R"; git archive 288d1d9 | tar x -C "$W/sf"; cd "$W/sf"; patch -p1 -s < "$R/experiments/certainty/certainty.patch"
  cd src; make -j4 profile-build ARCH=native > ../build.log 2>&1 ) &
B=$!
export GIT_LFS_SKIP_SMUDGE=1
[ -d "$W/fc" ] || git clone -q --depth 1 https://github.com/Disservin/fastchess "$W/fc"
[ -d "$W/books" ] || git clone -q --depth 1 https://github.com/official-stockfish/books "$W/books"
wait $B
make -C "$W/fc" -j4 > "$W/fc.log" 2>&1
python3 -m zipfile -e "$W/books/UHO_Lichess_4852_v1.epd.zip" "$W"
"$W/sf/src/stockfish" bench 2>&1 | grep "Nodes searched" | grep -q 2753196 && echo "SETUP OK bench 2753196"
