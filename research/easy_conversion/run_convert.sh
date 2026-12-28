#!/bin/bash
# Conversion test worker. usage: run_convert.sh PATCH POSITIONS LEADER_NODES DEFENDER_NODES VARIANT...   (base is always played too)
set -e
R=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$R/../.." && pwd); W=$(mktemp -d); P=$1; Q=$2; L=$3; D=$4; shift 4
cp -r "$ROOT/src" "$ROOT/scripts" "$W/"; (cd "$W" && patch -s -p1 < "$R/$P")
(cd "$W/src" && rm -f ./*.o stockfish && make -j"$(nproc)" build ARCH=x86-64-avx2 > "$W/build.log" 2>&1) || { tail -20 "$W/build.log"; exit 1; }
B=$(cd "$W/src" && ./stockfish bench 2>&1 | awk '/Nodes searched/{print $4}'); echo "bench $B"; [ "$B" = 2812857 ] || { echo "WRONG BENCH"; exit 1; }
python3 -c "import chess, numpy" 2>/dev/null || pip install -q chess numpy
cd "$R"; SF_ENGINE="$W/src/stockfish" python3 exp_convert.py play "$W/out.json" "$Q" "$L" "$D" "$@"
python3 -c "
import json
for k, v in json.load(open('$W/out.json')).items(): print('DATA', k, ''.join(str(int(2*x)) for x in v))   # 0 loss 1 draw 2 win, in position order"
