#!/bin/bash
# Build master 288d1d9 + verify.patch in ~/rv (sf: switches, sflog: also probes). Needs ~/ttx from ../setup.sh
set -e
R=$(cd "$(dirname "$0")/../../.." && pwd); mkdir -p ~/rv; cd ~/rv
for v in sf sflog; do
  [ -d $v ] || git clone -q "$R" $v
  (cd $v; git checkout -q 288d1d9; git checkout -q -- src; git apply $R/experiments/ttdepth/verify/verify.patch; [ $v = sf ] || sed -i 's/#ifdef RVLOG/#if 1/' src/search.cpp
   cd src; make -j2 $([ $v = sf ] && echo profile-build || echo build) ARCH=native > ~/rv/$v.log 2>&1) &
done; wait
sf/src/stockfish bench 2>&1 | grep -q "Nodes searched  : 2753196"
RVLOG=/dev/null sflog/src/stockfish bench 2>&1 | grep -q "Nodes searched"
ls ~/ttx/fc/fastchess ~/ttx/UHO_Lichess_4852_v1.epd && echo VERIFY SETUP OK
