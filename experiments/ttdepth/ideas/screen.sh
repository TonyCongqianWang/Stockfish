#!/bin/bash
# screen.sh NODES MINUTES SEED "switches" "switches" ...: one match after the other against the same engine without switches
B=${B:-$HOME/id/src/stockfish}; n=$1; m=$2; s=$3; shift 3
for o in "$@"; do NEW=$B BASE=$B CHUNK=${CHUNK:-400} python3 "$(dirname "$0")/../run.py" idea "$o" $n $m $s | tail -1; s=$((s+1)); done
