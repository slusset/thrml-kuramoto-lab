"""Apply the SA-1 rules to the output of anchors.py: python3 analyze.py OUT.csv"""
import csv, sys
from collections import defaultdict

D = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    D[r["part"], r["network"], float(r["T"]), float(r["B"]), int(r["references"]), r["placement"], float(r["link"])].append(r)
keys = sorted({k[:-1] for k in D}, key=str)
LINKS = sorted({k[-1] for k in D})


def won(r): return int(r["right"]) == 8
def rate(k, l): return sum(map(won, D[k + (l,)])) / len(D[k + (l,)])


def point(k):
    p = None
    for l in reversed(LINKS):
        if rate(k, l) < .95: break
        p = l
    return p


def auc(good, bad, col):
    g, b = [float(r[col]) for r in good], [float(r[col]) for r in bad]
    return sum((x > y) + .5 * (x == y) for x in g for y in b) / (len(g) * len(b))


print("links", LINKS)
for k in keys:
    print(*k, "| success %", *[round(100 * rate(k, l), 1) for l in LINKS], "| point", point(k))
for net in ("all", "ring"):
    for B in (6.0, 1.0):
        for n, pl in ((0, "none"), (1, "random"), (8, "spread")):
            R = [D["main", net, 3.0, B, n, pl, l] for l in LINKS]
            tot = lambda c: [round(100 * sum(int(r[c]) for r in x) / (8 * len(x)), 1) for x in R]
            print(net, B, n, "right %", tot("right"), "inverse %", tot("inverse"))
    for l in LINKS:
        k = ("main", net, 3.0, 6.0, 1, "random")
        x = D[k + (l,)]
        if .1 <= rate(k, l) <= .9:
            print(net, "one strong, link", l, "AUC all links", *[(c, round(auc([r for r in x if won(r)], [r for r in x if not won(r)], c), 3)) for c in ("all_links", "outside_links")])
        print("   ", net, l, "mean satisfaction all/inside/outside", *[round(sum(float(r[c]) for r in x) / len(x), 3) for c in ("all_links", "inside_links", "outside_links")])
    x = D["main", net, 3.0, 6.0, 0, "none", 1.0]
    g, b = [r for r in x if won(r)], [r for r in x if int(r["inverse"]) == 8]
    print(net, "no reference, strength 1:", len(g), "right", len(b), "inverse; AUC", round(auc(g, b, "all_links"), 3))
