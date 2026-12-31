#!/bin/bash
# games.sh "chBad=0 ..." NODES|TC MINUTES SEED: engine with these switches against itself with none (= master)
B=${B:-~/re/src/stockfish}; B=${B/#\~/$HOME}; NEW=$B BASE=$B CHUNK=${CHUNK:-400} python3 "$(dirname "$0")/../run.py" research "$1" $2 $3 $4 | tail -${TAIL:-1}
