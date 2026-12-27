import os, chess, chess.engine
ENGINE = os.environ.get("SF_ENGINE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src/stockfish")

def open_engine(hash_mb=16, wdl=True):
    e = chess.engine.SimpleEngine.popen_uci(ENGINE)
    e.configure({"Threads": 1, "Hash": hash_mb})
    if wdl:
        e.configure({"UCI_ShowWDL": True})
    return e

def cp(score, pov):
    """Centipawn score from `pov`'s perspective, mates clipped to +-3000."""
    return score.pov(pov).score(mate_score=3000)
