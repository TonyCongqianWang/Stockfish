#!/bin/bash
# run_log.sh LOGENGINE BOOK SECS SEED OUTDIR
d=$(dirname "$0"); mkdir -p $5
for i in 1 2 3 4; do RSLOG=$5/$i.log python3 $d/../verify/probe.py $1 $2 1000000 $3 $4$i $5/unused$i & done; wait; python3 $d/an.py $5/?.log
