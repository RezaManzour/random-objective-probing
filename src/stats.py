import contextlib
import io

with contextlib.redirect_stdout(io.StringIO()):
    from analyze import *
fam = []
for si in (0, 1):
    for a, b, ca, cb in (
        ("rop", "check", 10, 1),
        ("rop", "inj", 10, 10),
        ("ropm", "check", 10, 10),
        ("ropm", "injm", 10, 10),
    ):
        A, Bm = DM[si, a, 10].astype(float), DM[si, b, cb].astype(float)
        d = A.mean(1) - Bm.mean(1)
        q = boot(A - Bm)
        fam.append(
            [
                si,
                a,
                b,
                *q,
                wilcoxon(d, zero_method="zsplit").pvalue,
                int((d > 1e-9).sum()),
                int((d < -1e-9).sum()),
            ]
        )
o = np.argsort([x[6] for x in fam])
mx = 0
for r, i in enumerate(o):
    mx = max(mx, min(1, (len(fam) - r) * fam[i][6]))
    fam[i].append(mx)
for x in fam:
    print(x[:3], "%.1f [%.1f,%.1f] p=%.2g" % tuple(x[3:7]), x[7:9], "Holm %.2g" % x[9])
L = [(t, s) for t in bad if t[1] != "obj" for s in seeds]
ec = json.load(open("../results/equiv_check.json"))
for si in (0, 1):
    same = {(e[0], e[2], e[3]) for e in ec if e[1] == si and e[5] == "same"}
    for ks in (["under", "over"], ["under"], ["over"]):
        S = [
            (t, s)
            for t in bad
            if t[1] in ks
            for s in seeds
            if not D[t[0], si, t[2], s]["val_flag"] and (t[0], t[2], s) not in same
        ]
        g = lambda fn: (
            "%d/%d=%.1f"
            % (
                sum(fn(D[t[0], si, t[2], s]) for t, s in S),
                len(S),
                100 * np.mean([fn(D[t[0], si, t[2], s]) for t, s in S]),
            )
        )
        print(
            si,
            ks,
            "n",
            len(S),
            "checker",
            g(lambda r: r["sol_flag"]),
            *(f"P{b} " + g(lambda r: any(P(r)[:b])) for b in (1, 3, 5, 10)),
            *(f"I{b} " + g(lambda r: any(J(r)[:b])) for b in (5, 10)),
        )
print("\nfault table")
for f, k, x in bad:
    v = [100 * (1 - mat([(f, k, x)], si, lambda r: r["val_flag"]).mean()) for si in (0, 1, 2)]
    if v[0] >= 50:
        print(
            f,
            x,
            *("%.0f" % z for z in v),
            "checker S %.0f"
            % (100 * (1 - mat([(f, k, x)], 0, lambda r: r["val_flag"] or r["sol_flag"]).mean())),
            "rp S %.0f"
            % (100 * (1 - mat([(f, k, x)], 0, lambda r: r["val_flag"] or any(P(r))).mean())),
        )
bt = [b for p in sorted(glob.glob("../results/bench_*.json")) for b in json.load(open(p))]
F = [b for b in bt if b["kind"] != "equiv"]
print(
    "bench",
    len({b["inst"] for b in bt}),
    "faulty",
    len(F),
    "undecided",
    sum(b["st"] == "to" for b in F),
    "accepted by value",
    [(b["inst"], b["fault"], b["sol_flag"]) for b in F if b["st"] != "to" and not b["val_flag"]],
    "eq undecided",
    sum(b["st"] == "to" for b in bt if b["kind"] == "equiv"),
    "eq flagged",
    sum(b["val_flag"] for b in bt if b["kind"] == "equiv"),
    "refst",
    {b["refst"] for b in bt},
)
pt = [p[2] for b in bt for p in b["probe"]]
print("ft06 probe time med/max", np.median(pt), max(pt))
