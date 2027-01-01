"""confirm.py SEED CHUNKS SIZE TC LOG: rsGap=2 vs master, one thread, same binary. Even chunks use master's constants, odd chunks
change 43 constants (the same way for both engines, new values per chunk). Results are appended to LOG; rerun to resume."""
import subprocess, sys, os, re, time
W = os.environ.get("W", os.path.expanduser("~/ttx")); E = os.environ.get("ENG", os.path.expanduser("~/fz/src/stockfish"))
seed, chunks, size, tc, log = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
done = set(re.findall(r"^chunk (\d+) ", open(log).read(), re.M)) if os.path.exists(log) else set()
for c in range(chunks):
    k = seed * 1000 + c
    if str(k) in done: continue
    t = time.time(); fuzz = k if c % 2 else 0
    out = subprocess.run([W + "/fc/fastchess", "-engine", "cmd=" + E, "name=new", "option.rsGap=2", "-engine", "cmd=" + E, "name=base",
        "-each", "tc=" + tc, "timemargin=50", "option.Hash=16", "option.Threads=1", f"option.fuzz={fuzz}",
        "-openings", f"file={W}/UHO_Lichess_4852_v1.epd", "format=epd", "order=random", "-srand", str(k),
        "-rounds", str(size // 2), "-games", "2", "-repeat", "-concurrency", "4", "-draw", "movenumber=34", "movecount=8",
        "score=20", "-resign", "movecount=3", "score=600", "-ratinginterval", "0", "-report", "penta=true"],
        capture_output=True, text=True, cwd=W).stdout
    m = re.findall(r"Ptnml\(0-2\): \[(\d+), (\d+), (\d+), (\d+), (\d+)\]", out)
    bad = len(re.findall(r"disconnect|loses on time|illegal|stall|crash", out, re.I))
    if not m: print("NO RESULT", out[-800:], flush=True); sys.exit(1)
    line = f"chunk {k} {'fuzz' if fuzz else 'plain'} tc={tc} penta={','.join(m[-1])} errors={bad} t={int(time.time()-t)}"
    print(line, flush=True); open(log, "a").write(line + "\n")
