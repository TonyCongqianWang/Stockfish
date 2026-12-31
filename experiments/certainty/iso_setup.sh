#!/bin/bash
# v13 and v11 of the outstanding bundle (fishtest 6b3593647628cc4accf9af98), both on master's network: isolates the search changes.
set -e
W=${W:-$HOME/certx}; cd "$W"
[ -d vsrc ] || git init -q vsrc
for t in v11:4640f8beb90be45e19fc40c24894f0b448948858 v13:43a5946abede1301c206deee2a1825867d1d8318; do
  n=${t%%:*}; c=${t##*:}
  git -C vsrc fetch -q --depth=1 https://github.com/Viren6/stockfish "$c"; rm -rf "$n"; mkdir "$n"; git -C vsrc archive "$c" | tar x -C "$n"
  sed -i -E 's/nn-[0-9a-f]{12}\.nnue"/nn-36f9fbc7c134.nnue"/' "$n/src/evaluate.h"; cp sf/src/nn-36f9fbc7c134.nnue "$n/src/"
  ( cd "$n/src"; make -j4 build ARCH=native > ../build.log 2>&1 )
done
v11/src/stockfish bench 2>&1 | grep "Nodes searched" | grep -q 2939432 && v13/src/stockfish bench 2>&1 | grep "Nodes searched" | grep -q 2372465 && echo "ISO OK"
