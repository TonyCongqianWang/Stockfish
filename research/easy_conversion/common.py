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

def outcome(b):
    """Result of a finished game, else None. Do NOT use b.outcome(claim_draw=True): it also reports a draw when the side to
    move merely has a legal move that would repeat a third time, which ended winning games as draws (see README)."""
    o = b.outcome()
    if o is None and (b.is_repetition(3) or b.halfmove_clock >= 100):
        o = chess.Outcome(chess.Termination.THREEFOLD_REPETITION if b.is_repetition(3) else chess.Termination.FIFTY_MOVES, None)
    return o

def bare_king_win(b, lead):
    """Side `lead` has a queen or rook against a bare king and it is its own move: a trivial win that low-node searches may shuffle away."""
    return b.turn == lead and chess.popcount(b.occupied_co[not lead]) == 1 and bool(b.pieces(chess.QUEEN, lead) | b.pieces(chess.ROOK, lead))
