"""run.py NAME "opt=val opt=val" NODES|TC MINUTES SEED  -- knob engine vs master in chunks, pooled pentanomial."""
import subprocess, sys, os, re, math, time
W = os.environ.get("W", os.path.expanduser("~/certx"))
name, opts, nodes, mins, seed = sys.argv[1], sys.argv[2].split(), sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
sf = os.environ.get("NEW", W + "/sf/src/stockfish"); base = os.environ.get("BASE", W + "/sf/src/stockfish")
t0 = time.time(); tot = [0] * 5; chunk = 0; bad = 0; size = int(os.environ.get("CHUNK", 600)); last = 0
while time.time() - t0 + last < mins * 60:
    t = time.time()
    cmd = [W + "/fc/fastchess", "-engine", "cmd=" + sf, "name=new"] + ["option." + o for o in opts] + [
        "-engine", "cmd=" + base, "name=base"] + ["option." + o for o in os.environ.get("BASEOPT", "").split()] + ["-each", *(["tc=" + nodes, "timemargin=50"] if "+" in nodes else [nodes, "timemargin=50"] if nodes.startswith("st=") else ["tc=inf", "nodes=" + nodes]), "option.Hash=16", "option.Threads=1",
        "-openings", f"file={W}/UHO_Lichess_4852_v1.epd", "format=epd", "order=random", "-srand", str(seed * 1000 + chunk),
        "-rounds", str(size // 2), "-games", "2", "-repeat", "-concurrency", "4", "-draw", "movenumber=34", "movecount=8",
        "score=20", "-resign", "movecount=3", "score=600", "-ratinginterval", "0", "-report", "penta=true"]
    if "PGN" in os.environ: cmd += ["-pgnout", "file=" + os.environ["PGN"], "nodes=true", "timeleft=true"]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=W).stdout
    m = re.findall(r"Ptnml\(0-2\): \[(\d+), (\d+), (\d+), (\d+), (\d+)\]", out)
    for l in re.findall(r".*(?:disconnect|loses on time|illegal|stall|crash).*", out, re.I):
        if not re.search(r"(Crashed|Timeouts): 0", l): print("  ERROR:", l.strip()[:160], flush=True)
    bad += len(re.findall(r"disconnect|loses on time|illegal|stall|crash", out, re.I))
    if not m: print("NO RESULT", out[-800:], flush=True); break
    tot = [a + int(b) for a, b in zip(tot, m[-1])]; chunk += 1; last = time.time() - t
    n = sum(tot); mu = sum(c * i / 4 for i, c in enumerate(tot)) / n
    sd = math.sqrt(sum(c * (i / 4 - mu) ** 2 for i, c in enumerate(tot)) / n / n)
    elo = lambda p: -400 * math.log10(1 / p - 1)
    print(f"{name} [{' '.join(opts)}] nodes={nodes} games={2*n} penta={tot} elo={elo(mu):.2f} +- {(elo(mu+1.96*sd)-elo(mu-1.96*sd))/2:.2f} errors={bad} t={int(time.time()-t0)}s", flush=True)
