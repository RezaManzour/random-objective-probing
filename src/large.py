"""Three random probes at size L (time limit 20 s per solve) on the constraint faults that value matching accepts there.
Undecided probes are kept as undecided. usage: python large.py"""

import glob
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor

from models import build, gen
from run import SIZES, schedule_end
from verify import direction, solve


def one(job):
    f, sd, faults = job
    I = gen(f, *SIZES[f][2], sd)
    ref = build(f, I)
    v = solve(ref)[2]
    H = math.ceil(1.25 * schedule_end(f, I, v))
    r = random.Random(f"large{f}{sd}")
    out = dict(f=f, seed=sd, ref=[], faults={x: [] for x in faults})
    for _ in range(3):
        o = direction(f, ref, r)
        q = solve(ref, o, H)
        out["ref"].append((q[0], round(q[3], 3)))
        for x in faults:
            if q[0] != "opt":
                out["faults"][x].append((None, 0))
                continue
            w = solve(build(f, I, x), o, H)
            out["faults"][x].append(
                (
                    None if w[0] not in ("opt", "inf") else w[0] == "inf" or w[1] != q[1],
                    round(w[3], 3),
                )
            )
    return out


if __name__ == "__main__":
    R = [json.loads(l) for p in glob.glob("../results/[A-Z]*_2_*.jsonl") for l in open(p)]
    S = {}
    for r in R:
        S.setdefault((r["f"], r["seed"]), [])
        if r["kind"] in ("under", "over") and r["st"] in ("opt", "inf") and not r["val_flag"]:
            S[r["f"], r["seed"]].append(r["fault"])
    J = sorted((f, s, sorted(x)) for (f, s), x in S.items())
    print(len(J), "instances", sum(len(j[2]) for j in J), "silent cases", flush=True)
    with ProcessPoolExecutor(3) as ex:
        out = list(ex.map(one, J))
    json.dump(out, open("../results/large_probes.json", "w"), indent=0)
    P = [p for o in out for p in o["ref"]]
    print("reference probes", len(P), "decided", sum(p[0] == "opt" for p in P))
    C = [(o["f"], x, p) for o in out for x, p in o["faults"].items()]
    for f in ("JSP", "FJSP", "RCPSP", "JSPWT", "SDST", ""):
        L = [c for c in C if f in ("", c[0])]
        print(
            f or "ALL",
            len(L),
            "exposed",
            sum(any(q[0] for q in c[2]) for c in L),
            "all undecided",
            sum(all(q[0] is None for q in c[2]) for c in L),
            "probes undecided",
            sum(q[0] is None for c in L for q in c[2]),
        )
