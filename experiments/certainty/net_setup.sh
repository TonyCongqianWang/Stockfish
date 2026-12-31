#!/bin/bash
# v13 of the bundle with its own eight networks and two options: NetFrom (threads needed to switch networks), NetSlice (nodes per network).
set -e
R=$(cd "$(dirname "$0")" && pwd); W=${W:-$HOME/certx}; cd "$W"
[ -d vsrc ] || git init -q vsrc
c=43a5946abede1301c206deee2a1825867d1d8318
git -C vsrc fetch -q --depth=1 https://github.com/Viren6/stockfish $c; rm -rf nets; mkdir nets; git -C vsrc archive $c | tar x -C nets
cd nets; patch -p1 -s < "$R/netswitch.patch"; cd src; make -j4 build ARCH=native > ../build.log 2>&1
./stockfish bench 2>&1 | grep "Nodes searched" | grep -q 2450991 && echo "NETS OK"
