"""Extra runs after the SA-1 result was seen. They explain it and do not decide a rule."""
import sys
from multiprocessing import Pool
import numpy as np
import anchors as A


def groups(mean, free):
    return np.array([mean[g * A.SIZE:(g + 1) * A.SIZE][free[g * A.SIZE:(g + 1) * A.SIZE]].mean() for g in range(A.GROUPS)])


def balance(job):
    """No reference and no outside links, with new seeds: numbers of right and inverse groups."""
    kind, seed = job
    a, b, out = A.network(kind, seed % 200)
    m = groups(A.simulate(A.N, a, b, np.where(out, 0., 1.), [], 6., 3., 2000, 100, A.hash_seed(job, 77))[0], np.ones(A.N, bool))
    return kind, int((m >= .5).sum()), int((m <= -.5).sum())


def one_reference(job):
    """One strong reference: kind of failure, and satisfaction with and without the links of the reference."""
    kind, strength, burn, seed = job
    a, b, out = A.network(kind, seed)
    pin = A.references(np.random.default_rng([seed, 1, 7]), 1, "random")
    w, free = np.where(out, strength, 1.), np.ones(A.N, bool)
    free[pin] = False
    mean, link = A.simulate(A.N, a, b, w, pin, 6., 3., burn, 100, A.hash_seed(job, 78))
    m = groups(mean, free)
    far = ~(np.isin(a, pin) | np.isin(b, pin))
    return (kind, strength, burn), int((m >= .5).sum()), int((m <= -.5).sum()), (w * link).sum() / w.sum(), (w * link)[far].sum() / w[far].sum()


def auc(g, b):
    return float("nan") if not g or not b else sum((x > y) + .5 * (x == y) for x in g for y in b) / len(g) / len(b)


if __name__ == "__main__":
    A.lib()
    with Pool() as p:
        R = p.map(balance, [(k, s) for k in ("all", "ring") for s in range(1000, 2000)], chunksize=20)
        for k in ("all", "ring"):
            x = np.array([r[1:] for r in R if r[0] == k])
            d = x[:, 0] - x[:, 1]
            print("balance", k, "right %", 100 * x[:, 0].sum() / 8000, "inverse %", 100 * x[:, 1].sum() / 8000,
                  "z", round(d.sum() / np.sqrt(x.sum()), 2), "variance ratio", round(d.var() / x.sum(1).mean(), 2))
        R = p.map(one_reference, [(k, l, t, s) for t in (2000, 20000) for k in ("all", "ring") for l in (.2, .5, 1.) for s in range(200)], chunksize=5)
        for key in sorted({r[0] for r in R}, key=str):
            x = [r for r in R if r[0] == key]
            good, inv = [r for r in x if r[1] == 8], [r for r in x if r[2] == 8]
            mix = [r for r in x if r[1] < 8 and r[2] < 8]
            mean = lambda y, i: round(float(np.mean([r[i] for r in y])), 4) if y else None
            print(*key, "| right", len(good), "all inverse", len(inv), "mixed", len(mix),
                  "| satisfaction right/inverse/mixed", mean(good, 3), mean(inv, 3), mean(mix, 3),
                  "| AUC right over inverse: all links", round(auc([r[3] for r in good], [r[3] for r in inv]), 3),
                  "without the reference's links", round(auc([r[4] for r in good], [r[4] for r in inv]), 3),
                  "| right over mixed", round(auc([r[4] for r in good], [r[4] for r in mix]), 3))
