"""SA-1, second test: a group that lost its reference, and a group that holds a wrong meaning.

  python3 loss.py check               old results are the same, and known answers
  python3 loss.py run OUT.csv         the run that the rules describe (temperature 3)
  python3 loss.py calm OUT.csv        the repeat at temperature 2, without the conditions with 2 references
  python3 loss.py table OUT.csv       the numbers that the rules use
"""
import csv, gzip, os, sys
from collections import defaultdict
from multiprocessing import get_context
import numpy as np
import anchors as A

HEAT = 3.0
LINKS = [0, .05, .1, .2, .3, .5, 1]
HEAD = "part,network,B,each,affected,where,link,seed,right,inverse,inside_right,inside_failed,inside_others,between_right,between_failed,others_right".split(",")


def conditions():
    """(part, network, B, references in each group, affected groups, which groups have references)"""
    for kind, B in (("all", 6.0), ("ring", 6.0), ("all", 1.0)):
        yield "silent", kind, B, 1, 4, "others"               # all start right; 4 groups have no reference
        for each in (1, 2, 4):
            yield "change", kind, B, each, 8, "own"           # all start with the old meaning; all have references
            for lost in (1, 4):
                yield "change", kind, B, each, lost, "others"  # the affected groups have no reference
        for wrong in (1, 4):
            yield "wrong", kind, B, 0, wrong, "none"          # only the affected groups start wrong
            for each in (1, 4):
                for where in ("others", "own"):               # own: each group has references
                    yield "wrong", kind, B, each, wrong, where


def one(job):
    (part, kind, B, each, affected, where), seed = job
    a, b, out = A.network(kind, seed)
    rng = np.random.default_rng([seed, 11])
    hit = np.zeros(A.GROUPS, bool)
    hit[rng.permutation(A.GROUPS)[:affected]] = True
    inner = [rng.permutation(A.SIZE) for _ in range(A.GROUPS)]
    has = [g for g in range(A.GROUPS) if where == "own" or (where == "others" and not hit[g])]
    pins = [g * A.SIZE + int(x) for g in has for x in inner[g][:each]]
    start = {"silent": np.ones(A.GROUPS), "change": -np.ones(A.GROUPS), "wrong": np.where(hit, -1, 1)}[part]
    free = np.ones(A.N, bool)
    free[pins] = False
    ga, gb, rows = a // A.SIZE, b // A.SIZE, []
    for k, strength in enumerate(LINKS):
        w = np.where(out, strength, 1.0)
        mean, link = A.simulate(A.N, a, b, w, pins, B, HEAT, 2000, A.RECORD, A.hash_seed(job, k), np.repeat(start, A.SIZE))
        m = np.array([mean[g * A.SIZE:(g + 1) * A.SIZE][free[g * A.SIZE:(g + 1) * A.SIZE]].mean() for g in range(A.GROUPS)])
        right, bad = m >= .5, m < .5
        inside = np.array([link[~out & (ga == g)].mean() for g in range(A.GROUPS)])
        def between(s):   # links from groups in s to all other groups
            x = out & (s[ga] != s[gb])
            return round(float(link[x].mean()), 4) if x.any() else ""
        mean_of = lambda s: round(float(inside[s].mean()), 4) if s.any() else ""
        rows.append([part, kind, B, each, affected, where, strength, seed, int((right & hit).sum()), int(((m <= -.5) & hit).sum()),
                     mean_of(right & hit), mean_of(bad & hit), mean_of(~hit), between(right & hit), between(bad & hit), int((right & ~hit).sum())])
    return rows


def check():
    A.check()
    old = list(csv.DictReader(gzip.open(os.path.join(A.HERE, "result.csv.gz"), "rt")))
    jobs = [(c, 3) for c in A.conditions()]
    new = [dict(zip(A.HEAD, map(str, r))) for j in jobs for r in A.one(j)]
    assert new == [r for r in old if r["seed"] == "3"]
    print(f"first test: {len(new)} old results are the same")
    n = A.N                                                     # a start state is used, and a pinned node overrides it
    a, b, out = A.network("all", 0)
    got, _ = A.simulate(n, a, b, np.ones(len(a)), [0], 1.0, 1e-3, 0, 1, 1, -np.ones(n))
    assert got[0] == 1 and (got[1:] == -1).all()
    print("start state: correct")


def table(path):
    D = defaultdict(list)
    for r in csv.DictReader(open(path)):
        D[tuple(r[c] for c in HEAD[:6]), float(r["link"])].append(r)
    avg = lambda x, c: (lambda v: f"{sum(v)/len(v):.3f}" if v else "-")([float(r[c]) for r in x if r[c] != ""])
    for k in sorted({k for k, _ in D}, key=str):
        n = int(k[4])
        share = [sum(int(r["right"]) for r in D[k, l]) / n / len(D[k, l]) for l in LINKS]
        p = None
        for l, s in zip(reversed(LINKS), reversed(share)):
            if s < .95: break
            p = l
        oth = [sum(int(r["others_right"]) for r in D[k, l]) / max(1, 8 - n) / len(D[k, l]) for l in LINKS]
        print(*k, "| affected right %", *[round(100 * s, 1) for s in share], "| from", p, "| others right %", *[round(100 * s, 1) for s in oth])
        for l in LINKS:
            x = D[k, l]
            failed = n * len(x) - sum(int(r["right"]) for r in x)
            if failed >= 20:
                print("      link", l, "failed", failed, "| inside: failed", avg(x, "inside_failed"), "right", avg(x, "inside_right"), "others", avg(x, "inside_others"),
                      "| between: failed", avg(x, "between_failed"), "right", avg(x, "between_right"))


if __name__ == "__main__":
    if sys.argv[1] == "check": check()
    elif sys.argv[1] == "table": table(sys.argv[2])
    else:
        A.lib()
        calm = sys.argv[1] == "calm"
        HEAT = 2.0 if calm else 3.0            # the workers are forked after this line
        jobs = [(c, s) for c in conditions() if not (calm and c[3] == 2) for s in range(A.RUNS)]
        with get_context("fork").Pool() as pool, open(sys.argv[2], "w", newline="") as f:
            out = csv.writer(f); out.writerow(HEAD)
            for rows in pool.imap(one, jobs, chunksize=8): out.writerows(rows)
