import collections
import glob
import json

import numpy as np
from scipy.stats import wilcoxon

rng = np.random.default_rng(0)
R = []
for p in sorted(glob.glob("../results/[A-Z]*_*_*.jsonl")):
    R += [json.loads(l) for l in open(p)]
FAM = ["JSP", "FJSP", "RCPSP", "JSPWT", "SDST"]
KN = {"under": "Omitted/weakened", "over": "Spurious/tightened", "obj": "Objective"}
seeds = sorted({r["seed"] for r in R})
NS = len(seeds)
D = {(r["f"], r["si"], r["fault"], r["seed"]): r for r in R}
faults = [(f, k, x) for f, k, x in sorted({(r["f"], r["kind"], r["fault"]) for r in R})]
bad = [t for t in faults if t[1] != "equiv"]
eq = [t for t in faults if t[1] == "equiv"]


def boot(M, n=4000):  # two-way cluster bootstrap: faults x instances
    M = np.asarray(M, float)
    a, b = M.shape
    o = []
    for _ in range(n):
        o.append(M[rng.integers(0, a, a)][:, rng.integers(0, b, b)].mean())
    return M.mean() * 100, *np.percentile(o, [2.5, 97.5]) * 100


mat = lambda L, si, key: np.array([[key(D[f, si, x, s]) for s in seeds] for f, k, x in L])
O = {}
print(
    "records",
    len(R),
    "seeds",
    NS,
    "faulty",
    len(bad),
    "equiv",
    len(eq),
    "solver status",
    collections.Counter(r["st"] for r in R),
)
pr = [p for r in R for p in r["probe"]]
print("probes", len(pr), "undecided", sum(not p[4] for p in pr))
ij = [p for r in R for p in r["inj"]]
print("inject", len(ij), "invalid", sum(not p[3] for p in ij))
print("\nRQ1 false acceptance % on a single instance: value | value+checker")
for si in (0, 1, 2):
    for lab, sub in (
        [(f, [t for t in bad if t[0] == f]) for f in FAM]
        + [(k, [t for t in bad if t[1] == k]) for k in KN]
        + [("ALL", bad)]
    ):
        a = boot(1 - mat(sub, si, lambda r: r["val_flag"]))
        b = boot(1 - mat(sub, si, lambda r: r["val_flag"] or r["sol_flag"]))
        O["rq1", si, lab] = (a, b)
        print(
            si,
            f"{lab:6} n={len(sub):2}  {a[0]:5.1f} [{a[1]:.1f},{a[2]:.1f}]   {b[0]:5.1f} [{b[1]:.1f},{b[2]:.1f}]",
        )
never = [
    (f, x)
    for f, k, x in bad
    if not any(
        D[f, si, x, s]["val_flag"]
        or D[f, si, x, s]["sol_flag"]
        or any(p[3] for p in D[f, si, x, s]["probe"])
        for si in (0, 1, 2)
        for s in seeds
    )
]
print("never revealed by anything", never)
P = lambda r, mode="mixed", hf=1.25: [p[3] for p in r["probe"] if p[0] == mode and p[1] == hf]
J = lambda r: [p[2] for p in r["inj"] if p[3]]


def det(t, si, i, m, c):  # detection by method m with c candidate solves, starting at seed index i
    f, k, x = t
    g = lambda j: D[f, si, x, seeds[(i + j) % NS]]
    if m == "value":
        return any(g(j)["val_flag"] for j in range(c))
    if m == "check":
        return any(g(j)["val_flag"] or g(j)["sol_flag"] for j in range(c))
    if m == "inj":
        r = g(0)
        return r["val_flag"] or any(J(r)[: c - 1])
    if m == "rop":
        r = g(0)
        return r["val_flag"] or any(P(r)[: c - 1])
    if m == "ropm":
        return any(g(j // 2)["val_flag"] if j % 2 == 0 else P(g(j // 2))[0] for j in range(c))
    if m == "injm":
        return any(
            g(j // 2)["val_flag"] if j % 2 == 0 else (J(g(j // 2)) + [False] * 9)[(j // 2) % 2]
            for j in range(c)
        )


MET = ["value", "check", "inj", "injm", "rop", "ropm"]
DM = {}
for si in (0, 1):
    print(f"\nRQ2 detection % size {si}: budget", MET)
    for c in (1, 2, 4, 6, 8, 10):
        row = []
        for m in MET:
            M = np.array([[det(t, si, i, m, c) for i in range(NS)] for t in bad])
            DM[si, m, c] = M
            O["rq2", si, m, c] = boot(M)
            row.append("%.1f [%.1f,%.1f]" % O["rq2", si, m, c])
        print(c, *row, sep=" | ")
    print(
        "false alarms at 10:",
        {m: int(sum(det(t, si, i, m, 10) for t in eq for i in range(NS))) for m in MET},
        "of",
        len(eq) * NS,
    )
    for c in (6, 10):
        for k in list(KN) + FAM:
            idx = [i for i, t in enumerate(bad) if k in t]
            print(c, k, {m: round(DM[si, m, c][idx].mean() * 100, 1) for m in MET})
        for m, b in (
            ("ropm", "check"),
            ("ropm", "injm"),
            ("ropm", "value"),
            ("rop", "inj"),
            ("rop", "ropm"),
        ):
            d = DM[si, m, c].mean(1) - DM[si, b, c].mean(1)
            w = wilcoxon(d, zero_method="zsplit").pvalue
            q = boot(DM[si, m, c].astype(float) - DM[si, b, c])
            print(
                f"  c={c} {m}-{b}: {q[0]:.1f} pp [{q[1]:.1f},{q[2]:.1f}] p={w:.2g} better/worse faults {(d > 1e-9).sum()}/{(d < -1e-9).sum()}"
            )
    print(
        "hard for ropm c=10:",
        [
            (t[0], t[2], round(DM[si, "ropm", 10][i].mean() * 100))
            for i, t in enumerate(bad)
            if DM[si, "ropm", 10][i].mean() < 0.95
        ],
    )
print("\nAmong silent (value-accepted) cases: share exposed by b probes on SAME instance")
for si in (0, 1):
    for ks in (["under", "over"], ["under"], ["over"], ["obj"]):
        S = [
            (t, s) for t in bad if t[1] in ks for s in seeds if not D[t[0], si, t[2], s]["val_flag"]
        ]
        print(
            si,
            ks,
            len(S),
            "checker %.1f" % (100 * np.mean([D[t[0], si, t[2], s]["sol_flag"] for t, s in S])),
            *(
                f"b={b}: {100 * np.mean([any(P(D[t[0], si, t[2], s])[:b]) for t, s in S]):.1f}"
                for b in (1, 3, 5, 10)
            ),
            *(
                f"inj{b}: {100 * np.mean([any(J(D[t[0], si, t[2], s])[:b]) for t, s in S]):.1f}"
                for b in (5, 10)
            ),
        )
print("\nAblation (size 0, constraint faults, per-probe & 5 probes, no value check)")
cf = [t for t in bad if t[1] != "obj"]
for mode, hf in (("mixed", 1.0), ("mixed", 1.25), ("mixed", 2.0), ("nonneg", 1.25)):
    for k in ("under", "over"):
        L = [D[t[0], 0, t[2], s] for t in cf if t[1] == k for s in seeds]
        print(
            mode,
            hf,
            k,
            "1:%.1f 5:%.1f"
            % (
                100 * np.mean([P(r, mode, hf)[0] for r in L]),
                100 * np.mean([any(P(r, mode, hf)[:5]) for r in L]),
            ),
        )
print("\ntime ms: value / probe / inj median,p95")
for si in (0, 1, 2):
    v = [r["t"] * 1e3 for r in R if r["si"] == si]
    p = [
        x[5] * 1e3
        for r in R
        if r["si"] == si
        for x in r["probe"]
        if x[0] == "mixed" and x[1] == 1.25
    ]
    q = [x[4] * 1e3 for r in R if r["si"] == si for x in r["inj"]]
    print(si, *(f"{np.median(z):.1f},{np.percentile(z, 95):.1f}" if z else "-" for z in (v, p, q)))
import pickle

pickle.dump((O, {k: v.mean() for k, v in DM.items()}), open("../results/summary.pkl", "wb"))
print("\nbenchmarks")
B = [b for p in sorted(glob.glob("../results/bench_*.json")) for b in json.load(open(p))]
for i in sorted({b["inst"] for b in B}):
    L = [b for b in B if b["inst"] == i]
    g = lambda ks, k: sum(not b[k] for b in L if b["kind"] in ks)
    print(
        i,
        L[0]["ref"],
        L[0]["refst"],
        "accepted by value under/over/obj",
        *(f"{g([k], 'val_flag')}/{sum(b['kind'] == k for b in L)}" for k in KN),
        "after checker",
        sum(not (b["val_flag"] or b["sol_flag"]) for b in L if b["kind"] != "equiv"),
        "equiv flagged",
        sum(b["val_flag"] for b in L if b["kind"] == "equiv"),
        "to",
        [b["fault"] for b in L if b["st"] == "to"],
    )
    if L[0]["probe"]:
        print(
            "  probes",
            [
                (b["fault"], sum(p[0] for p in b["probe"]), [p[1] for p in b["probe"]].count("to"))
                for b in L
            ],
            "max s",
            max(p[2] for b in L for p in b["probe"]),
        )
