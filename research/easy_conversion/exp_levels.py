"""Fixed 3x handicap at several budgets, plus the 'decision loss' signal. Positions: eval < 250.
Usage: exp_levels.py regret | play <leader_nodes> <defender_nodes> <games> [limit]"""
import json, random, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
Lim = chess.engine.Limit
POS = [p for p in json.load(open("endgame_positions.json")) if p["eval"] < 250]

def play(a):
    p, seed, ln, dn = a; rng = random.Random(seed); L, D = open_engine(wdl=False), open_engine(wdl=False)
    try:
        b = chess.Board(p["fen"]); hi = dr = 0; res = 0.5
        for ply in range(300):
            o = b.outcome(claim_draw=True)
            if o: res = 0.5 if o.winner is None else float(o.winner); break
            e, n = (L, ln) if b.turn else (D, dn)
            r = e.play(b, Lim(nodes=rng.randint(int(.7 * n), int(1.3 * n))), info=chess.engine.INFO_SCORE)
            s = cp(r.info["score"], True) if "score" in r.info else 0
            hi = max(hi, 0) + 1 if s >= 1500 else min(hi, 0) - 1 if s <= -1500 else 0
            dr = dr + 1 if s == 0 else 0            # consecutive plies: both engines say dead draw
            if abs(hi) >= 6: res = float(hi > 0); break
            if dr >= 16: break
            b.push(r.move)
        return {"fen": p["fen"], "eval": p["eval"], "res": res, "plies": ply}
    finally: L.quit(); D.quit()

def regret(p, points=6, ref=100000, deep=200000):
    """Follow a strong line; at the leader's turns, how much does a cold quick search give away?"""
    e = open_engine(hash_mb=64); b = chess.Board(p["fen"]); out = {5000: [], 20000: []}
    try:
        def val(mv):
            c = b.copy(); c.push(mv)
            if c.is_game_over(): return (1.0, 1000) if c.is_checkmate() else (0.5, 0)
            i = e.analyse(c, Lim(nodes=deep), game=object())
            return i["wdl"].white().expectation(), max(-1000, min(1000, cp(i["score"], True)))
        k = 0
        while k < points and not b.is_game_over(claim_draw=True):
            mv = e.play(b, Lim(nodes=ref), game=object()).move
            if b.turn:
                k += 1; picks = {n: [e.play(b, Lim(nodes=int(n * f)), game=object()).move for f in (.7, 1, 1.3)] for n in out}
                v = {m: val(m) for m in {mv} | {m for x in picks.values() for m in x}}
                bw, bc = max(x[0] for x in v.values()), max(x[1] for x in v.values())
                for n in out: out[n] += [(bw - v[m][0], bc - v[m][1]) for m in picks[n]]
            b.push(mv)
        m = lambda x, j: sum(y[j] for y in x) / max(len(x), 1)
        return {"fen": p["fen"], **{f"{t}_{n}": m(out[n], j) for n in out for j, t in enumerate(("wdl", "cp"))}}
    finally: e.quit()

if __name__ == "__main__":
    lim = int(sys.argv[-1]) if sys.argv[-2] == "limit" else len(POS); P = POS[:lim]
    with Pool(4) as pool:
        if sys.argv[1] == "regret": r = pool.map(regret, P, chunksize=1); fn = "regret.json"
        else:
            ln, dn, g = map(int, sys.argv[2:5]); fn = f"levels_{ln}.json"
            r = pool.map(play, [(p, 104729 * i + k, ln, dn) for i, p in enumerate(P) for k in range(g)], chunksize=1)
    json.dump(r, open(fn, "w")); print(fn, len(r), flush=True)
