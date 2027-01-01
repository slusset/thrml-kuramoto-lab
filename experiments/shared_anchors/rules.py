"""Rules 1 and 4 of the second SA-1 test: python3 rules.py OUT.csv"""
import csv, sys
from collections import defaultdict
import numpy as np
D = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])): D[r["part"], r["network"], r["B"], r["each"], r["affected"], r["where"], float(r["link"])].append(r)
avg = lambda x, c: (lambda v: float(np.mean(v)) if v else None)([float(r[c]) for r in x if r[c] != ""])
tot = defaultdict(lambda: [0, 0, 0, 0, []])
for k, x in sorted(D.items(), key=str):
    n = int(k[4]); ok = sum(int(r["right"]) for r in x)
    if k[0] == "silent":
        d = avg(x, "inside_others") - avg(x, "inside_right"); print("silent", *k[1:3], "link", k[6], "stay %", round(100 * ok / n / len(x), 1), "inside gap", round(d, 3), "SILENT" if ok / n / len(x) >= .95 and abs(d) < .05 else "not")
    elif n * len(x) - ok >= 20 and n < 8:
        f, o, bf, br = (avg(x, c) for c in ("inside_failed", "inside_others", "between_failed", "between_right"))
        hidden, visible = o - f < .05, (bf < .90 if ok == 0 else bf <= br - .5)
        t = tot[k[5], k[2]]; t[0] += 1; t[1] += hidden; t[2] += visible; t[3] += hidden and not visible
        if not (hidden and visible): t[4].append((k, round(o - f, 3), round(bf, 2), br and round(br, 2)))
for k, t in tot.items(): print(k, "conditions", t[0], "hidden inside", t[1], "visible between", t[2], "hidden and not visible", t[3], *t[4], sep="\n     ")
