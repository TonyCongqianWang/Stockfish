"""instrument_tm.py SRC_DIR: log every time management decision to stderr; clock counted in nodes (nodestime, budget taken from the GUI clock each move).
env TMRUN=x: keep searching until x times the stopping time (the normal stopping point is flagged). env TMP="name=value,...": formula constants."""
import sys
d = sys.argv[1]
def sub(f, *ab):
    s = open(d + "/" + f).read()
    for a, b in ab: assert s.count(a) == 1, (f, a, s.count(a)); s = s.replace(a, b)
    open(d + "/" + f, "w").write(s)
sub("timeman.cpp", ("if (availableNodes == -1)  // Only once at game start", "if (true)"))
s = open(d + "/search.cpp").read(); tail = " * 1.05;" if "highBestMoveEffort * 1.05;" in s else ";"
sub("search.cpp",
 ("// Main search function for both PV and non-PV nodes\n", '''// Main search function for both PV and non-PV nodes
'''),
 ("bool Search::Worker::iterative_deepening()", '''static double tmp(const char* name, double def) {
    const char* e = getenv("TMP_");
    if (!e) return def;
    const char* p = strstr(e, name);
    return p && p[strlen(name)] == '=' ? atof(p + strlen(name) + 1) : def;
}
bool Search::Worker::iterative_deepening()''') if "bool Search::Worker::iterative_deepening()" in s else ("void Search::Worker::iterative_deepening()", "void Search::Worker::iterative_deepening()"),
 ("interpolate(double(rootDepth - lastBestMoveDepth), 4.96, 18.79, 0.639, 1.712), 0.629,", "interpolate(double(rootDepth - lastBestMoveDepth), pS0, pS1, 0.639, 1.712), 0.629,"),
 ("            u64 nodesEffort = rootMoves[0].effort", '''            static const double pS0 = tmp("s0", 4.96), pS1 = tmp("s1", 18.79), pK = tmp("k", 1.0), pRun = tmp("run", 1.0);
            u64 nodesEffort = rootMoves[0].effort'''),
 ("* bestMoveInstability * highBestMoveEffort" + tail, "* bestMoveInstability * highBestMoveEffort * pK;"),
 ("            auto elapsedTime = elapsed();\n", '''            auto elapsedTime = elapsed();
            fprintf(stderr, "T %d %d %lld %lld %.0f %.4f %.4f %.4f %.4f %.4f %d %s %d\\n", rootDepth, rootDepth - lastBestMoveDepth,
                    (long long) elapsedTime, (long long) mainThread->tm.optimum(), totalTime, fallingEval, timeReduction, reduction,
                    bestMoveInstability, highBestMoveEffort, int(nodesEffort), UCIEngine::move(rootMoves[0].pv[0], false).c_str(), int(rootMoves[0].score));
'''),
 ("if (elapsedTime > std::min(totalTime, double(mainThread->tm.maximum()))", '''if (!wouldStop && elapsedTime > std::min(totalTime, double(mainThread->tm.maximum())))
                wouldStop = true, stopReduction = timeReduction;
            if (elapsedTime > pRun * std::min(totalTime, double(mainThread->tm.maximum()))'''),
 ("    int  searchAgainCounter = 0;\n", "    int  searchAgainCounter = 0;\n    bool wouldStop = false;\n    double stopReduction = 0;\n"),
 ("    mainThread->previousTimeReduction = timeReduction;", "    mainThread->previousTimeReduction = wouldStop ? stopReduction : timeReduction;"),
 ("(elapsed > tm.maximum() || stopOnPonderhit)", "(elapsed > tm.maximum() * (getenv(\"TMMAX\") ? atof(getenv(\"TMMAX\")) : 1.0) || stopOnPonderhit)"))
