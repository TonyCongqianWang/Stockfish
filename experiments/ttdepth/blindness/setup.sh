#!/bin/bash
# Build the reporting engine (master 288d1d9 + eng.patch) in ~/blind; needs ~/ttx from ../setup.sh for the book
set -e
R=$(cd "$(dirname "$0")/../../.." && pwd); D=$HOME/blind; mkdir -p $D
[ -d $D/sf ] || git clone -q "$R" $D/sf
cd $D/sf; git checkout -q 288d1d9; git checkout -q -- src; git apply "$R/experiments/ttdepth/blindness/eng.patch"
cd src; make -j4 profile-build ARCH=native > $D/build.log 2>&1
./stockfish bench 2>&1 | grep "Nodes searched" | grep -q 2753196 && ls $HOME/ttx/UHO_Lichess_4852_v1.epd && echo "BLIND SETUP OK"
