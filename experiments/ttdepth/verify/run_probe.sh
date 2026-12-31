#!/bin/bash
# run_probe.sh SECS SEED
d=$(dirname "$0")
for i in 1 2 3 4; do python3 $d/probe.py ~/rv/sflog/src/stockfish ~/ttx/UHO_Lichess_4852_v1.epd 1000000 $1 $2$i ~/rv/probe_$2_$i.log & done; wait
python3 $d/an.py ~/rv/probe_$2_?.log
