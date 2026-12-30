"""Compares the numbers in the paper with the raw results.
usage: python check_paper.py                      prints every checked statement as recomputed from results/
       python check_paper.py ../IICAI2027_paper.docx   also checks that the Word file contains each of them
Point estimates are recomputed here directly from the raw records. Intervals and p-values come from stats.py.
"""

import collections
import contextlib
import glob
import io
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    from sensitivity import FAMS, LOFO
    from stats import *
import llm_analyze as LA
from models import FAULTS
from table5_ci import equal_time, table5, total_time

C = []  # (place, text that the paper must contain)


def c(place, *t):
    C.extend((place, x) for x in t)


RAW = [json.loads(l) for p in glob.glob("../results/[A-Z]*_*_*.jsonl") for l in open(p)]
BAD = [r for r in RAW if r["kind"] != "equiv"]
pc = lambda L: "%.1f" % (100 * np.mean(L))
sel = lambda si, g: [r for r in BAD if r["si"] == si and (g == "ALL" or g in (r["f"], r["kind"]))]
acc = lambda L: pc([not r["val_flag"] for r in L])
acc2 = lambda L: pc([not (r["val_flag"] or r["sol_flag"]) for r in L])
# --- design
k = collections.Counter(x for f in FAULTS.values() for x, l in f.items() for _ in l)
assert (k["under"], k["over"], k["obj"], k["equiv"]) == (30, 21, 15, 15)
c(
    "Setup",
    "66 faults comprise 30 omitted",
    "21 spurious or tightened",
    "15 objective faults",
    "15 correct rewrites",
    "450 instances in total",
)
assert len({(r["f"], r["si"], r["seed"]) for r in RAW}) == 450
pr = [p for r in RAW for p in r["probe"]]
assert all(p[4] for p in pr)
c("Setup", f"All {len(pr):,} probes")
assert sum(r["st"] == "to" for r in RAW) == 5 and all(
    (r["f"], r["si"]) == ("JSP", 2) for r in RAW if r["st"] == "to"
)
c("Setup", "except five at the large JSP size")
E = [r for r in RAW if r["kind"] == "equiv"]
assert not any(
    r["val_flag"] or r["sol_flag"] or any(p[3] for p in r["probe"]) or any(i[2] for i in r["inj"])
    for r in E
)
c("Setup", f"All {len(E):,} solves of the correct rewrites")
assert all(i[3] for r in RAW for i in r["inj"])  # every injection check is usable
OPT = dict(
    ft06=55,
    la01=666,
    la02=655,
    la03=597,
    la04=590,
    la05=593,
    la06=926,
    la07=890,
    la08=863,
    la09=951,
    la10=958,
)
assert all(b["ref"] == OPT[b["inst"]] for b in bt)
c("Setup", "published optima on all 11 JSP instances")
# --- Table III
NM = {
    "JSP": "JSP (",
    "FJSP": "FJSP (",
    "RCPSP": "RCPSP (",
    "JSPWT": "JSP-WT (",
    "SDST": "FS-SDST (",
    "under": "Omitted/weakened",
    "over": "Spurious/tightened",
    "obj": "Objective",
    "ALL": "All faults",
}
for g, n in NM.items():
    c(
        "Table III",
        "ROW "
        + n
        + "|"
        + "|".join([acc(sel(s, g)) for s in (0, 1, 2)] + [acc2(sel(s, g)) for s in (0, 1, 2)]),
    )
I = lambda q: "%.1f [%.1f, %.1f]" % tuple(q)
c(
    "RQ1",
    f"V accepts {I(O['rq1', 0, 'ALL'][0])}% of the faulty models",
    *(I(O["rq1", s, "ALL"][0]) + "%" for s in (1, 2)),
    f"still accepts {acc(sel(2, 'RCPSP'))}% there",
    f"to {acc2(sel(0, 'ALL'))}%, {acc2(sel(1, 'ALL'))}%, and {acc2(sel(2, 'ALL'))}%",
)
v = lambda f, x: [
    "%.0f"
    % (
        100
        * np.mean([not r["val_flag"] for r in BAD if (r["f"], r["fault"], r["si"]) == (f, x, s)])
    )
    for s in (0, 1, 2)
]
c(
    "RQ1",
    "{}%, {}%, and {}% of the small, medium, and large instances".format(
        *v("SDST", "O_permutation")
    ),
    "on {}%, {}%, and {}%.".format(*v("JSP", "U_noov_last_machine")),
)
assert not any(r["sol_flag"] for r in BAD if r["kind"] == "over" and not r["val_flag"])
c(
    "Abstract",
    f"value matching accepts {acc(sel(0, 'ALL'))} percent",
    f"still accepts {acc(sel(2, 'ALL'))} percent",
)
# --- Table IV
for lab, m, n in (
    ("Fixed, V", "value", 1),
    ("Fixed, V+C", "check", 1),
    ("Fixed, V+I", "inj", 10),
    ("Fixed, V+RP", "rop", 10),
    ("Fresh, V", "value", 10),
    ("Fresh, V+C", "check", 10),
    ("Fresh, V+I", "injm", 10),
    ("Fresh, V+RP", "ropm", 10),
):
    c(
        "Table IV",
        "ROW "
        + lab
        + "|"
        + "|".join(f"{I(O['rq2', s, m, n])}|{DM[s, m, n].mean(1).min() * 100:.0f}" for s in (0, 1)),
    )
S = {(x[0], x[1], x[2]): x for x in fam}
pv = lambda x: "< 0.001" if x[9] < 0.001 else "= %.3f" % x[9] if x[9] < 0.1 else "= %.2f" % x[9]
di = lambda x: "%.1f points [%.1f, %.1f]" % tuple(x[3:6])
a, b = S[0, "rop", "check"], S[0, "rop", "inj"]
c("RQ2", "%.1f percentage points [%.1f, %.1f]" % tuple(a[3:6]), di(b), f"p {pv(a)} and p {pv(b)}")
a, b = S[1, "rop", "check"], S[1, "rop", "inj"]
c("RQ2", f"{di(a)} and {di(b)} (p {pv(a)} and p {pv(b)})")
rc = [
    pc(
        [
            r["val_flag"]
            or r["sol_flag"]
            or any(p[3] for p in r["probe"] if p[:2] == ["mixed", 1.25] and p[2] < 9)
            for r in sel(s, "ALL")
        ]
    )
    for s in (0, 1)
]
c("RQ2", f"to {rc[0]}% and {rc[1]}%")
a, b = S[0, "ropm", "check"], S[0, "ropm", "injm"]
c(
    "RQ3",
    f"V+C reaches {O['rq2', 0, 'check', 10][0]:.1f}% on small instances and V+RP {O['rq2', 0, 'ropm', 10][0]:.1f}%",
    f"{di(a)} is not significant (adjusted p {pv(a)})",
    f"({b[3]:.1f} points, adjusted p {pv(b)})",
)
i = [t[0::2] for t in bad].index(("SDST", "O_permutation"))
assert DM[0, "check", 10][i].mean() == 0 and DM[0, "value", 10][i].mean() == 0
c(
    "RQ3",
    f"Only {DM[1, 'check', 10][i].mean() * 100:.0f}% of the ten-instance runs",
    *(
        f"at least {DM[0, 'ropm', 10].mean(1).min() * 100:.0f}% of the runs on small instances and {DM[1, 'ropm', 10].mean(1).min() * 100:.0f}% on medium",
    ),
)
# --- Table V and exact check
for si, sn in ((0, "S"), (1, "M")):
    ECs = [e for e in ec if e[1] == si]
    sm = sum(e[5] == "same" for e in ECs)
    assert not any(e[5] == "unknown" for e in ECs)
    c("Exact check", f"{sm} of {len(ECs)}")
    same = {(e[0], e[2], e[3]) for e in ECs if e[5] == "same"}
    for ks, kn in ((["under"], "omitted"), (["over"], "spurious"), (["under", "over"], "all")):
        L = [
            r
            for r in BAD
            if r["si"] == si
            and r["kind"] in ks
            and not r["val_flag"]
            and (r["f"], r["fault"], r["seed"]) not in same
        ]
        q = lambda r, b: any(p[3] for p in r["probe"] if p[:2] == ["mixed", 1.25] and p[2] < b)
        c(
            "Table V",
            f"ROW {sn}, {kn} ({len(L)})|"
            + "|".join(
                [pc([r["sol_flag"] for r in L]), pc([any(x[2] for x in r["inj"]) for r in L])]
                + [pc([q(r, b) for r in L]) for b in (1, 3, 10)]
            ),
        )
for si in (0, 1):
    c("Table V", "%.1f points [%.1f, %.1f]" % table5(si)["difference"])
bu = json.load(open("../results/budget.json"))
q = [equal_time(s) for s in (0, 1)]
n = [[x["checks"] for x in bu if x["si"] == s] for s in (0, 1)]
assert [len(x) for x in n] == [367, 239] and max(map(max, n)) == 1000
assert all("%.1f" % x["probes"][0] == "94.6" for x in q)
c(
    "Equal time",
    f"median of {np.median(n[0]):.0f} checks on small and {np.median(n[1]):.0f} on medium",
)
c("Equal time", "exposes %.1f%% and %.1f%%, against 94.6%%" % tuple(x["injection"][0] for x in q))
c("Equal time", *("%.1f points [%.1f, %.1f]" % x["difference"] for x in q))
c("Abstract", "injection reaches %.1f percent" % q[0]["injection"][0])
c(
    "Equal time",
    "exposes only %.1f%% and %.1f%% in the same total" % tuple(total_time(s, 1) for s in (0, 1)),
)
over = [next(n for n in range(1, 200) if total_time(s, n) > 94.6) for s in (0, 1)]
c("Equal time", f"about {over[0]} candidates share a small", f"about {over[1]} share a medium")
ms = json.load(open("../results/missed.json"))
assert ms["outside"] == 0
c("RQ2", f"we drew {ms['inside']} schedules", f"above {1 - 0.05**0.1:.2f} at the 95% level")
mp = json.load(open("../results/more_probes.json"))
h = sorted(x[4] for x in mp)
assert h[0] == 0 < h[1]
c(
    "RQ2",
    f"each of the {len(mp)} missed cases. All but one",
    f"between {h[1] / 2:g}% and {h[-1] / 2:g}%",
)
# --- largest size, three probes on the constraint faults that pass the value test
lp = json.load(open("../results/large_probes.json"))
CL = {(r["f"], r["seed"], r["fault"]): r["sol_flag"] for r in BAD if r["si"] == 2}
pairs = [(CL[x["f"], x["seed"], k], v) for x in lp for k, v in x["faults"].items()]
hit, chk = sum(any(p[0] for p in v) for _, v in pairs), sum(z for z, _ in pairs)
ref = [(x["f"], p[0] == "opt") for x in lp for p in x["ref"]]
assert {f for f, ok in ref if not ok} == {"JSP"}
c("RQ2", f"we gave the {len(pairs)} constraint errors")
c("RQ2", f"exposed {hit} of them ({100 * hit / len(pairs):.1f}%)")
c("RQ2", f"checker rejected {chk} ({100 * chk / len(pairs):.1f}%)")
c(
    "RQ2",
    f"{sum(not ok for _, ok in ref)} of the {sum(f == 'JSP' for f, _ in ref)} reference probes",
)
# --- published instances
PO = {"SFJS1": 66, "SFJS2": 107, "SFJS3": 221, "SFJS4": 355, "SFJS5": 119, "SFJS6": 320}
PO |= {"SFJS7": 397, "SFJS8": 253, "SFJS9": 210, "SFJS10": 516, "MFJS1": 468, "MFJS2": 446}
PO |= {"MFJS3": 466, "MFJS5": 514} | OPT  # optima proved in the literature
pub = json.load(open("../results/published.json"))
assert all(x["ref"] == PO[x["inst"]] for x in pub if x["inst"] in PO) and len(PO) == 25
c("Setup", "proven optima of 14 FJSP instances")
for f in ("FJSP", "JSP"):
    G = [x for x in pub if x["f"] == f]
    Y = [y for x in G for y in x["faults"]]
    assert not any(
        y["value"] or y.get("check") or any(y.get("probe", []) + y.get("inj", []))
        for y in Y
        if y["kind"] == "equiv"
    )
    Y = [y for y in Y if y["kind"] != "equiv"]
    dec, passed = [y for y in Y if y["value"] is not None], [y for y in Y if y["value"] is False]
    cons = [y for y in passed if y["kind"] != "obj"]
    c("Published", f"V accepted {len(passed)} of {len(dec)} decided pairs")
    p_, i_ = (sum(any(y[k]) for y in cons) for k in ("probe", "inj"))
    c_ = sum(y["check"] for y in cons)
    q = [p[0] for x in G for p in x["probes"]]
    if f == "FJSP":
        c("Published", f"solved to optimality on {sum(x['st'] == 'opt' for x in G)} instances")
        c("Published", f"Of these, {len(cons)} are constraint errors")
        c("Published", f"Probing exposed {p_}, injection {i_}, and the checker {c_}")
    else:
        assert len(cons) == len(passed)
        c("Published", f"{sum(z != 'opt' for z in q)} of {len(q)} reference probes")
        c("Published", f"only {p_} of the {len(cons)} errors were exposed")
        c("Published", f"against {i_} for injection and {c_} for the checker")
# --- time per candidate
TM = []
for s in (0, 1):
    L = [r for r in RAW if r["si"] == s]
    tp = [sum(p[5] for p in r["probe"] if p[:2] == ["mixed", 1.25]) for r in L]
    TM.append([1000 * np.median(tp), 1000 * np.median([sum(x[4] for x in r["inj"]) for r in L])])
c("Time", f"{TM[0][0]:.0f} ms per candidate on small and {TM[1][0]:.0f} ms on medium")
c("Time", f"up to {max(p[2] for b in bt for p in b['probe']):.1f} s")
c("Time", f"against {TM[0][1]:.0f} ms and {TM[1][1]:.0f} ms for ten injection checks")
# --- leaving out one family
d = [[LOFO[s, "rop", "inj", f] for f in FAMS] for s in (0, 1)]
assert all(x[1] > 0 for y in d for x in y)
c(
    "RQ2",
    "between {:.1f} and {:.1f} points on small".format(
        *(g(x[0] for x in d[0]) for g in (min, max))
    ),
)
c(
    "RQ2",
    "between {:.1f} and {:.1f} points on medium".format(
        *(g(x[0] for x in d[1]) for g in (min, max))
    ),
)
x = LOFO[0, "ropm", "check", "SDST"]
c("RQ3", f"V+C leads by {-x[0]:.1f} points [{-x[2]:.1f}, {-x[1]:.1f}]")
# --- LLM study
cnt = lambda m, s: sum(r["status"] == s and m in (r["llm"], "Both") for r in LA.R)
W = [r for r in LA.OK if any(r["value"]) or any(r["check"]) or any(map(any, r["probe"]))]
for lab, s in (
    ("Written", None),
    ("Syntax error", "no_code"),
    ("Exception when run", "crash"),
    ("Wrong interface", "interface"),
    ("Testable", "ok"),
):
    c(
        "Table VI",
        "ROW "
        + lab
        + "|"
        + "|".join(
            str(sum(m in (r["llm"], "Both") for r in LA.R) if s is None else cnt(m, s))
            for m in ("7B", "14B", "Both")
        ),
    )
c(
    "Table VI",
    "ROW Wrong|"
    + "|".join(str(sum(m in (r["llm"], "Both") for r in W)) for m in ("7B", "14B", "Both")),
)
for lab, t in (("V", "V"), ("V+C", "V+C"), ("V+RP", "V+RP9")):
    u = [
        LA.summary([r for r in LA.OK if m in (r["llm"], "Both")])[t] for m in ("7B", "14B", "Both")
    ]
    c(
        "Table VI",
        f"ROW Accepted by {lab} (%)|"
        + "|".join("%.1f" % (100 * x["accepted"] / x["pairs"]) for x in u),
    )
assert LA.summary(LA.OK)["V"]["accepted_everywhere"] == 6
API = "ortools|CpModel|BoundedLinear|oolean literal|Literal|incompatible (function|constructor)"
err = [bool(re.search(API, r["err"])) for r in LA.R if r["status"] == "crash"]
c("RQ4", f"{len(err)} stop with an exception", f"{sum(err)} come from misuse of the solver")
c("RQ4", f"and {len(err) - sum(err)} from ordinary programming errors")
# --- ablation and cost
w = json.load(open("../results/weights.json"))
z = [[pc([any(o[5][i]) for o in w if o[1] == s]) for i in (0, 1, 2)] for s in (0, 1)]
c(
    "Ablation",
    "{}%, {}%, and {}% on small and ".format(*z[0]) + "{}%, {}%, and {}% on medium".format(*z[1]),
)


def ab(mode, hf, kd, n):
    return pc(
        [any(p[3] for p in r["probe"] if p[:2] == [mode, hf] and p[2] < n) for r in sel(0, kd)]
    )


c(
    "Ablation",
    f"{ab('mixed', 1.25, 'under', 5)}% of omitted and {ab('mixed', 1.25, 'over', 5)}% of spurious",
    f"{ab('nonneg', 1.25, 'under', 5)}% and {ab('nonneg', 1.25, 'over', 5)}%",
    "at most %.1f points"
    % max(
        abs(float(ab("mixed", h, k, 5)) - float(ab("mixed", 1.25, k, 5)))
        for h in (1.0, 2.0)
        for k in ("under", "over")
    ),
)
if __name__ == "__main__":
    T = None
    if len(sys.argv) > 1:
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        root = ET.fromstring(zipfile.ZipFile(sys.argv[1]).read("word/document.xml"))
        tx = lambda e: "".join(t.text or "" for t in e.iter(ns + "t"))
        T = " ".join(tx(p) for p in root.iter(ns + "p")).replace("\u2212", "-")
        ROWS = ["|".join(tx(x) for x in r.iter(ns + "tc")) for r in root.iter(ns + "tr")]
    bad_n = 0
    for place, t in C:
        if T is None:
            print(f"{place:12} {t}")
            continue
        ok = (
            any(
                r == t[4:]
                or (
                    t[4:].split("|")[0].endswith("(")
                    and r.startswith(t[4:].split("|")[0])
                    and r.split("|")[1:] == t[4:].split("|")[1:]
                )
                for r in ROWS
            )
            if t.startswith("ROW ")
            else t in T
        )
        bad_n += not ok
        print("OK      " if ok else "MISMATCH", f"{place:12} {t}")
    print(len(C), "statements", "" if T is None else f"checked, {bad_n} mismatches")
    sys.exit(bool(bad_n))
