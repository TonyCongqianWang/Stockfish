#!/bin/bash
# Build master 288d1d9 + research.patch in ~/re. Needs ~/ttx from ../setup.sh
set -e
R=$(cd "$(dirname "$0")/../../.." && pwd); [ -d ~/re ] || git clone -q "$R" ~/re
cd ~/re; git checkout -q 288d1d9; git checkout -q -- src; git apply $R/experiments/ttdepth/research/research.patch
cd src; make -j4 profile-build ARCH=native > ~/re.log 2>&1
./stockfish bench 2>&1 | grep -q "Nodes searched  : 2753196"; ls ~/ttx/fc/fastchess ~/ttx/UHO_Lichess_4852_v1.epd && echo RESEARCH SETUP OK
