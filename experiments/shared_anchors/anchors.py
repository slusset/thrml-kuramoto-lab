"""SA-1: how many fixed references do weakly linked groups need?

  python3 anchors.py check           known-answer checks
  python3 anchors.py run OUT.csv     the run that the rules describe
"""
import csv, ctypes, hashlib, itertools, os, subprocess, sys, tempfile
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS, SIZE, INSIDE, OUTSIDE = 8, 24, 6, 2
N = GROUPS * SIZE
LINKS = [0, .01, .02, .05, .1, .15, .2, .3, .5, 1]
RUNS, RECORD = 200, 100
LIB = None


def lib():
    global LIB
    if LIB is None:
        src = os.path.join(HERE, "spins.c")
        tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
        so = os.path.join(tempfile.gettempdir(), f"spins-{tag}.so")
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}"
            subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", tmp, src, "-lm"])
            os.rename(tmp, so)
        LIB = ctypes.CDLL(so)
    return LIB


def simulate(n, a, b, w, pinned, B, T, burn, record, seed, init=None):
    a, b = np.ascontiguousarray(a, np.int32), np.ascontiguousarray(b, np.int32)
    w, pin = np.ascontiguousarray(w, float), np.zeros(n, np.uint8)
    pin[list(pinned)] = 1
    mean, link = np.zeros(n), np.zeros(len(a))
    init = None if init is None else np.ascontiguousarray(init, np.int32)
    p = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    lib().run(n, len(a), p(a), p(b), p(w), p(pin), ctypes.c_double(B), ctypes.c_double(T),
              burn, record, ctypes.c_uint64(seed), None if init is None else p(init), p(mean), p(link))
    return mean, link


def pair(rng, stubs, bad):
    """Pair stubs at random, then repair bad or double pairs with swaps that make two good pairs."""
    key = lambda x, y: (min(x, y), max(x, y))
    while True:
        s = [tuple(p) for p in rng.permutation(stubs).reshape(-1, 2).tolist()]
        for _ in range(100 * len(s)):
            seen, wrong = set(), None
            for k, (x, y) in enumerate(s):
                if bad(x, y) or key(x, y) in seen:
                    wrong = k
                    break
                seen.add(key(x, y))
            if wrong is None:
                return np.array(s)
            j = int(rng.integers(len(s)))
            (x, y), (u, v) = s[wrong], s[j]
            have = {key(*p) for k, p in enumerate(s) if k not in (wrong, j)}
            new = [(x, v), (u, y)]
            if not any(bad(*p) or key(*p) in have for p in new) and key(*new[0]) != key(*new[1]):
                s[wrong], s[j] = new


def connected(n, edges):
    root = list(range(n))
    def find(x):
        while root[x] != x:
            x = root[x]
        return x
    for x, y in edges:
        root[find(x)] = find(y)
    return len({find(x) for x in range(n)}) == 1


def network(kind, seed):
    """Groups with 6 links inside and 2 outside for each node. Returns edges and a mark for outside links."""
    rng = np.random.default_rng([seed, kind == "ring"])
    inside = []
    for g in range(GROUPS):
        while True:
            e = pair(rng, np.repeat(np.arange(SIZE), INSIDE), lambda x, y: x == y)
            if connected(SIZE, e):
                break
        inside.append(e + g * SIZE)
    while True:
        if kind == "all":      # partners in any other group
            out = pair(rng, np.repeat(np.arange(N), OUTSIDE), lambda x, y: x // SIZE == y // SIZE)
        else:                  # one partner in the next group, one in the group before
            out = np.vstack([np.c_[g * SIZE + np.arange(SIZE), (g + 1) % GROUPS * SIZE + rng.permutation(SIZE)]
                             for g in range(GROUPS)])
        if connected(GROUPS, out // SIZE):
            break
    e = np.vstack(inside + [out])
    return e[:, 0], e[:, 1], np.arange(len(e)) >= len(e) - len(out)


def references(rng, count, place):
    if place == "one-group":
        return rng.integers(GROUPS) * SIZE + rng.choice(SIZE, count, replace=False)
    if place == "random":
        return rng.choice(N, count, replace=False)
    groups, out = rng.permutation(GROUPS), []          # "spread": equal numbers for the groups
    inner = [rng.permutation(SIZE) for _ in range(GROUPS)]
    for k in range(count):
        out.append(groups[k % GROUPS] * SIZE + inner[k % GROUPS][k // GROUPS])
    return np.array(out)


def conditions():
    """(part, network, T, B, burn, references, placement)"""
    for kind in ("all", "ring"):
        for B in (6.0, 1.0):
            yield "main", kind, 3.0, B, 2000, 0, "none"
            yield "main", kind, 3.0, B, 2000, 1, "random"
            for count in (2, 4, 8, 16):
                for place in ("one-group", "random", "spread"):
                    yield "main", kind, 3.0, B, 2000, count, place
        yield "short", kind, 3.0, 6.0, 200, 1, "random"
        for T in (2.0, 4.0):
            yield "heat", kind, T, 2 * T, 2000, 1, "random"


def one(job):
    (part, kind, T, B, burn, count, place), seed = job
    a, b, out = network(kind, seed)
    pins = references(np.random.default_rng([seed, count, 7]), count, place) if count else []
    free = np.ones(N, bool)
    free[list(pins)] = False
    rows = []
    for k, strength in enumerate(LINKS):
        w = np.where(out, strength, 1.0)
        mean, link = simulate(N, a, b, w, pins, B, T, burn, RECORD, hash_seed(job, k))
        m = [mean[g * SIZE:(g + 1) * SIZE][free[g * SIZE:(g + 1) * SIZE]].mean() for g in range(GROUPS)]
        rows.append([part, kind, T, B, burn, count, place, strength, seed,
                     sum(x >= .5 for x in m), sum(x <= -.5 for x in m),
                     round(float((w * link).sum() / w.sum()), 5),
                     round(float(link[~out].mean()), 5), round(float(link[out].mean()), 5)])
    return rows


def hash_seed(job, k):
    return int.from_bytes(hashlib.sha256(repr((job, k)).encode()).digest()[:8], "little")


HEAD = "part,network,T,B,burn,references,placement,link,seed,right,inverse,all_links,inside_links,outside_links".split(",")


def check():
    # 1. Against exact enumeration, with two pinned nodes and unequal links.
    rng = np.random.default_rng(1)
    n, edges = 10, [(i, j) for i in range(10) for j in range(i) if (i * 7 + j * 3) % 4 == 0]
    a, b = np.array(edges).T
    w, pins, B, T = rng.uniform(.1, 1, len(a)), [0, 4], 2.0, 2.5
    amp = w * np.where(np.isin(a, pins) | np.isin(b, pins), B, 1)
    Z, mean, link = 0, np.zeros(n), np.zeros(len(a))
    for s in itertools.product((1, -1), repeat=n):
        if s[0] == s[4] == 1:
            s = np.array(s); p = np.exp((amp * s[a] * s[b]).sum() / T)
            Z += p; mean += p * s; link += p * s[a] * s[b]
    got = simulate(n, a, b, w, pins, B, T, 1000, 2_000_000, 5)
    err = max(abs(got[0] - mean / Z).max(), abs(got[1] - link / Z).max())
    print(f"exact enumeration: largest error {err:.5f}"); assert err < .005
    # 2. The networks have the promised form.
    for kind in ("all", "ring"):
        for seed in range(20):
            a, b, out = network(kind, seed)
            assert (np.bincount(np.r_[a[~out], b[~out]], minlength=N) == INSIDE).all()
            assert (np.bincount(np.r_[a[out], b[out]], minlength=N) == OUTSIDE).all()
            d = (a // SIZE - b // SIZE) % GROUPS
            assert (d[~out] == 0).all() and (d[out] != 0).all()
            assert kind == "all" or set(d[out]) <= {1, GROUPS - 1}
            assert len({(min(x, y), max(x, y)) for x, y in zip(a, b)}) == len(a)
    for count in (2, 4, 8, 16):
        r = np.random.default_rng(3)
        assert len(set(references(r, count, "one-group") // SIZE)) == 1
        g = np.bincount(references(r, count, "spread") // SIZE, minlength=GROUPS)
        assert g.sum() == count and g.max() == max(1, count // GROUPS)
    print("networks and placements: correct")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        lib()
        jobs = [(c, s) for c in conditions() for s in range(RUNS)]
        with Pool() as pool, open(sys.argv[2], "w", newline="") as f:
            out = csv.writer(f); out.writerow(HEAD)
            for rows in pool.imap(one, jobs, chunksize=8):
                out.writerows(rows)
