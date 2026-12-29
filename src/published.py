"""Published instances: 20 FJSP instances of Fattahi et al. (all 14 faults) and the silent errors of bench.py on 11 JSP
instances. Every constraint fault that passes the value test gets three random probes and ten injection checks.
Limit 60 s per solve; undecided solves are kept as undecided. usage: python published.py"""

import glob
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

from bench import load
from inject import negative
from models import FAULTS, build, check
from verify import direction, solve

TL = 60


def load_fjsp(path):
    L = [[int(float(x)) for x in line.split()] for line in open(path) if line.strip()]
    n, m = L[0][:2]
    jobs = []
    for row in L[1 : n + 1]:
        it = iter(row)
        jobs.append([{next(it) - 1: next(it) for _ in range(next(it))} for _ in range(next(it))])
    assert len({len(j) for j in jobs}) == 1 and len(jobs) == n
    return dict(n=n, m=m, jobs=jobs)


def verdict(z, ref):
    """True: rejected, False: accepted, None: undecided."""
    if ref[0] != "opt" or z[0] not in ("opt", "inf"):
        return None
    return z[0] == "inf" or z[1] != ref[1]


def one(f, name):
    path = f"../data/fattahi/{name}.fjs"
    I = load(name) if f == "JSP" else load_fjsp(path)
    ref = build(f, I)
    base = solve(ref, tl=TL)
    out = dict(f=f, inst=name, st=base[0], ref=base[1], t=round(base[3], 3), faults=[], probes=[])
    if base[0] != "opt":
        return out
    silent = []
    for kind, names in FAULTS[f].items():
        for x in names:
            z = solve(build(f, I, x), tl=TL)
            r = dict(fault=x, kind=kind, st=z[0], value=verdict(z, base))
            if z[2]:
                bad, obj = check(f, I, z[2])
                r["check"] = bool(bad) or obj != z[1]
            out["faults"].append(r)
            if r["value"] is False and kind != "obj":
                silent.append(r)
    H = math.ceil(1.25 * base[1])
    rng = random.Random(f"published{name}")
    if silent:
        for _ in range(3):
            o = direction(f, ref, rng)
            q = solve(ref, o, H, tl=TL)
            out["probes"].append((q[0], round(q[3], 3)))
            for r in silent:
                w = (
                    solve(build(f, I, r["fault"]), o, H, tl=TL)
                    if q[0] == "opt"
                    else ("skip", 0, 0, 0)
                )
                r.setdefault("probe", []).append(verdict(w, q))
        for i in range(10):
            if i % 2 == 0:
                s = solve(ref, direction(f, ref, rng), H, incumbent=True)[2]
            else:
                s = negative(f, I, rng, i // 2, H)[1]
            for r in silent:
                w = solve(build(f, I, r["fault"]), fix=s) if s else ("to",)
                r.setdefault("inj", []).append(
                    None if w[0] == "to" else (w[0] == "opt") != (i % 2 == 0)
                )
    return out


if __name__ == "__main__":
    J = [("FJSP", os.path.basename(p)[:-4]) for p in sorted(glob.glob("../data/fattahi/*.fjs"))]
    J += [("JSP", x) for x in ["ft06"] + [f"la{i:02}" for i in range(1, 11)]]
    target = "../results/published.json"
    out = json.load(open(target)) if os.path.exists(target) else []  # finished instances are kept
    J = [j for j in J if j[1] not in {r["inst"] for r in out}]
    with ProcessPoolExecutor(4) as ex:
        for z in as_completed([ex.submit(one, *j) for j in J]):
            r = z.result()
            out.append(r)
            S = [x for x in r["faults"] if "probe" in x]
            print(r["inst"], r["st"], r["ref"], r["probes"], len(S), flush=True)
            for x in S:
                print("   ", x["fault"], x["check"], x["probe"], x["inj"], flush=True)
            out.sort(key=lambda r: (r["f"], r["inst"]))
            json.dump(out, open(target, "w"), indent=0)
