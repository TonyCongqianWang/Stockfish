import sys
d,thr,gate,hit,shadow,cnt=sys.argv[1],*map(int,sys.argv[2:7]); tm=True
p=d+"/src/search.h"; s=open(p).read(); a="    Eval::NNUE::AccumulatorCaches refreshTable;\n"; assert s.count(a)==1
s=s.replace(a,a+'''
    // Counts how often in a row searches of a position ended with the same bound type.
    // Entry: 11 bits key, 1 bit bound type, 4 bits count.
    struct BoundStreaks {
        std::array<u16, 32768> table{};

        static u16 tag(Key k, bool failHigh) { return u16((k >> 48) & 0xFFE0) | u16(failHigh << 4); }
        void       clear() { table.fill(0); }
        bool       confirmed(Key k, bool failHigh, int n) const {
            const u16 e = table[k & (table.size() - 1)];
            return (e & 0xFFF0) == tag(k, failHigh) && (e & 15) >= n;
        }
        void update(Key k, bool failHigh) {
            u16& e = table[k & (table.size() - 1)];
            e = (e & 0xFFF0) != tag(k, failHigh) ? tag(k, failHigh) : u16(e + ((e & 15) < 15));
        }
    } boundStreaks;
'''); open(p,"w").write(s)
p=d+"/src/search.cpp"; s=open(p).read()
def r(a,b):
    global s; assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
if tm:
    r("lastBestMoveDepth), 4.96, 18.79","lastBestMoveDepth), 6.46, 18.79"); r("1.077 + 2.229 * totBest","1.077 + 2.55 * totBest")
r("    mainHistory.fill(-5);\n","    mainHistory.fill(-5);\n    boundStreaks.clear();\n")
look=f"boundStreaks.confirmed(posKey, ttData.value >= beta, {1000 if shadow else thr})"
if cnt: look="[&]{ bool ok = "+look+"; dbg_hit_on(ok, 1); return ok; }()"
r("        && ttData.depth > depth - (ttData.value <= beta))\n",f'''        && (ttData.depth > depth - (ttData.value <= beta)
            || (ttData.depth > depth - (ttData.value <= beta) - 2{" && ttData.depth >= 5" if gate else ""}
                && (ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER))
                && !is_decisive(ttData.value)
                && {look})))
''')
a="    if (!excludedMove && !(rootNode && pvIdx))\n        ttWriter.write("
r(a,("    if (depth >= 5 && !excludedMove) dbg_hit_on(ttHit, 2);\n" if cnt else "")+f'''    if (depth >= 5{" && ttHit" if hit else ""} && !excludedMove && !(rootNode && pvIdx))
        boundStreaks.update(posKey, bestValue >= beta);
'''+a); open(p,"w").write(s)
