#!/bin/bash
# run_trap.sh SECS SEED FILES: ../verify/trap.py for ideas that make the search trust doubtful results less (or skip work); needs ideas/setup.sh
d=$(dirname "$0")/../verify; s=$1; e=$2; shift 2; O=${O:-$HOME/id}; E=${E:-$HOME/id/src/stockfish}; K=${K:-$HOME/ttx/UHO_Lichess_4852_v1.epd}
export TRAPV='|swD=3|swD=6|rcD=1|rsGap=1'
for i in 0 1 2 3; do python3 $d/trap.py $E $K $s $e $i 4 $O/trap_${e}_$i.txt "$@" & done; wait
cat $O/trap_${e}_?.txt; echo "rows $(cat $O/trap_${e}_?.txt | wc -l)"
