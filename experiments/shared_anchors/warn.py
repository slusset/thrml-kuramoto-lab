"""After the run: does satisfaction separate runs that succeed from runs that fail? python3 warn.py OUT.csv"""
import csv, sys
from collections import defaultdict
D = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    if r["part"] == "main" and r["references"] == "1" and float(r["link"]) >= .1:
        D[r["network"], r["B"], r["link"]].append(r)
for k, x in D.items():
    g, b = [r for r in x if r["right"] == "8"], [r for r in x if r["right"] != "8"]
    out = []
    for c in ("all_links", "inside_links", "outside_links"):
        a, z = [float(r[c]) for r in g], [float(r[c]) for r in b]
        out.append(f"{c} {sum(a)/len(a):.3f}/{sum(z)/len(z):.3f} auc {sum((p>q)+.5*(p==q) for p in a for q in z)/len(a)/len(z):.3f}")
    print(*k, "right", len(g), "other", len(b), "all inverse", sum(r["inverse"] == "8" for r in b), "|", " | ".join(out))
