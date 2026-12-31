#!/bin/bash
# games.sh "rvMask=6 ..." NODES|TC MINUTES SEED: engine with these switches against itself with none (= master)
B=~/rv/sf/src/stockfish; NEW=$B BASE=$B CHUNK=${CHUNK:-400} python3 "$(dirname "$0")/../run.py" verify "$1" $2 $3 $4 | tail -${TAIL:-1}
