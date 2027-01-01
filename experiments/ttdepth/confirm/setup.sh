#!/bin/bash
# Build master 288d1d9 + fuzz.patch in ~/fz. Needs ~/ttx from ../setup.sh
set -e
R=$(cd "$(dirname "$0")/../../.." && pwd); [ -d ~/fz ] || git clone -q "$R" ~/fz
cd ~/fz; git checkout -q 288d1d9; git checkout -q -- src; git apply $R/experiments/ttdepth/confirm/fuzz.patch
cd src; make -j4 profile-build ARCH=native > ~/fz.log 2>&1
b() { printf "$1bench\nquit\n" | ./stockfish 2>&1 | grep -a "Nodes searched" | grep -q " $2$"; }
b "" 2753196; b "setoption name rsGap value 2\n" 2043819; b "setoption name fuzz value 1\n" 2487727
ls ~/ttx/fc/fastchess ~/ttx/UHO_Lichess_4852_v1.epd && echo CONFIRM SETUP OK
