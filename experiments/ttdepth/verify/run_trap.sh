#!/bin/bash
# run_trap.sh SECS SEED FILES
d=$(dirname "$0"); s=$1; e=$2; shift 2
for i in 0 1 2 3; do python3 $d/trap.py ~/rv/sf/src/stockfish ~/ttx/UHO_Lichess_4852_v1.epd $s $e $i 4 ~/rv/trap_${e}_$i.txt "$@" & done; wait
cat ~/rv/trap_${e}_?.txt; echo "rows $(cat ~/rv/trap_${e}_?.txt | wc -l)"
