"""Why the check failed: how often does a group with no reference and no outside links change its meaning on its own?"""
from multiprocessing import Pool
import numpy as np
import anchors as A
def one(j):
    T, burn, s = j
    a, b, out = A.network("all", s)
    m = A.simulate(A.N, a, b, np.where(out, 0., 1.), [], 1., T, burn, 100, A.hash_seed(j, 5), np.ones(A.N))[0].reshape(A.GROUPS, A.SIZE).mean(1)
    return (m >= .5).sum(), (m <= -.5).sum()
if __name__ == "__main__":
    A.lib()
    with Pool() as p:
        for T in (2., 2.5, 3.):
            for burn in (200, 2000, 10000):
                x = np.array(p.map(one, [(T, burn, s) for s in range(100)]))
                print("T", T, "sweeps", burn, "still right %", 100 * x[:, 0].sum() / 800, "inverse %", 100 * x[:, 1].sum() / 800)
