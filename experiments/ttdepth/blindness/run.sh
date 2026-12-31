#!/bin/bash
# run.sh N SECS SEED: four processes, then the compact summary
D=$HOME/blind; cd "$(dirname "$0")"; rm -f $D/o_$3_*.jsonl
for i in 0 1 2 3; do python3 blind.py $D/sf/src/stockfish $HOME/ttx/UHO_Lichess_4852_v1.epd $1 $2 $(($3*10+i)) $D/o_$3_$i.jsonl & done; wait
python3 compact.py $D/o_$3_*.jsonl
