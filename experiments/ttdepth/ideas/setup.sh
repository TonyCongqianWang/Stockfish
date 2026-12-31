#!/bin/bash
# Build master 288d1d9 + ideas.patch in ~/id. Needs ~/ttx from ../setup.sh
set -e
R=$(cd "$(dirname "$0")/../../.." && pwd); [ -d ~/id ] || git clone -q "$R" ~/id
cd ~/id; git checkout -q 288d1d9; git checkout -q -- src; git apply $R/experiments/ttdepth/ideas/ideas.patch
cd src; make -j4 profile-build ARCH=native > ~/id.log 2>&1
./stockfish bench 2>&1 | grep -q "Nodes searched  : 2753196"; ls ~/ttx/fc/fastchess ~/ttx/UHO_Lichess_4852_v1.epd && echo IDEAS SETUP OK
