import sys,re
d,shadow,pf,tm=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
p=d+"/src/search.h"; s=open(p).read(); i=s.index("    // How often in a row a position's stored results"); j=s.index("    } confirmations;")
s=s[:i]+'''    // How often in a row a position's stored results kept the same bound type.
    // Entry: 11 key bits, 1 bit bound type, 4 bits count.
    struct Confirmations {
        std::array<u16, 32768> table{};

        static u16 tag(Key k, bool high) { return u16((k >> 48) & 0xFFE0) | u16(high << 4); }
        u16*       entry(Key k) { return &table[k & (table.size() - 1)]; }
        void       clear() { table.fill(0); }
        int        streak(Key k, bool high) {
            const u16 e = *entry(k);
            return (e & 0xFFF0) == tag(k, high) ? e & 15 : -1;
        }
        void update(Key k, bool high) {
            u16& e = *entry(k);
            e      = (e & 0xFFF0) != tag(k, high) ? tag(k, high) : u16(e + ((e & 15) < 15));
        }
'''+s[j:]
open(p,"w").write(s)
p=d+"/src/search.cpp"; s=open(p).read()
if shadow: s=s.replace("ttData.value >= beta) >= kStreak","ttData.value >= beta) >= 1000"); assert ">= 1000" in s
if pf: a="    prefetch(tt.get_cluster(pos.prefetch_key(move)));\n"; assert s.count(a)==1; s=s.replace(a,a+"    prefetch(confirmations.entry(pos.prefetch_key(move)));\n")
if tm!="0": a="* bestMoveInstability * highBestMoveEffort;"; assert s.count(a)==1; s=s.replace(a,f"* bestMoveInstability * highBestMoveEffort * {tm};")
open(p,"w").write(s)
