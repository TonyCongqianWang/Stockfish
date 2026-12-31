#!/bin/bash
# rotate.sh NODES MINUTES SEED: v13 with its eight networks in turn against v13 with its first network only,
# both one thread and fixed nodes. A slice is 4096 nodes instead of 65536 because the searches are short.
set -e
R=$(cd "$(dirname "$0")/.." && pwd); export W=${W:-$HOME/ttx}; D=$HOME/rot; mkdir -p $D
for v in one rot; do
  [ -d $D/$v ] || git clone -q --branch v13 https://github.com/Viren6/stockfish $D/$v
  cd $D/$v; git checkout -q 43a5946ab; git checkout -q -- src
  if [ $v = rot ]; then sed -i 's/return threadCount >= 4;/return threadCount >= 1;/; s/NetSlice      = 65536;/NetSlice      = 4096;/' src/evaluate.h; [ -f src/nn-35415c76e052.nnue ] || cp ../one/src/*.nnue src/ ; fi
  cd src; make -j4 build ARCH=native > ../b.log 2>&1
done
$D/one/src/stockfish bench 2>&1 | grep -q 2450991; $D/rot/src/stockfish bench 2>&1 | grep -q 2420514; echo ROT SETUP OK
NEW=$D/rot/src/stockfish BASE=$D/one/src/stockfish CHUNK=${CHUNK:-200} python3 $R/run.py rotation "" $1 $2 $3
