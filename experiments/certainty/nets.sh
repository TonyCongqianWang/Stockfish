#!/bin/bash
# nets.sh I SUFFIX MINUTES SEED: v13 switching between all eight networks against v13 with network I only (1 thread, 40000 nodes per move).
R=$(cd "$(dirname "$0")" && pwd); export W=${W:-$HOME/certx}; N=$W/nets/src
f=$(grep -oE 'EvalFileDefaultName[2-8]? "nn-[0-9a-f]{12}.nnue"' $N/evaluate.h | sed -n "$1p" | cut -d'"' -f2); [ -f "$N/$f" ] || { echo "no network $1"; exit 1; }
NEW=$N/stockfish BASE=$N/stockfish BASEOPT="EvalFile=$N/$f" CHUNK=${CHUNK:-400} python3 "$R/run.py" "nets$1$2" "NetSlice=2048 NetFrom=1" 40000 "$3" "$4"
