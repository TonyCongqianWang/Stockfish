"""games.py GAMES.pgn OUT.json: one game per opening as fen, UCI moves, clock before each move in ms."""
import sys, re, json, chess
out, seen = [], set()
for g in re.split(r'(?=\[Event )', open(sys.argv[1]).read())[1:]:
    t = dict(re.findall(r'\[(\w+) "(.*?)"\]', g))
    if t.get("Result", "*") == "*" or t["FEN"] in seen: continue
    seen.add(t["FEN"]); b = chess.Board(t["FEN"]); mv, ck, left = [], [], [5000, 5000]
    for i, (san, tl) in enumerate(re.findall(r'(?:\d+\.+ )?(\S+) \{[^}]*?tl=([\d.]+)s', g)):
        m = b.parse_san(san); mv.append(m.uci()); b.push(m); ck.append(left[:]); left[i % 2] = int(float(tl) * 1000)
    out.append(dict(fen=t["FEN"], mv=mv, ck=ck))
json.dump(out, open(sys.argv[2], "w")); print(len(out), "games", sum(len(g["mv"]) for g in out), "plies")
