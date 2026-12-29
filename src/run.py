"""Main experiment. usage: run.py family size_index first_seed last_seed"""

import json
import math
import random
import sys

from inject import negative
from models import *
from verify import *

SIZES = {
    "JSP": [(3, 3), (5, 4), (8, 5)],
    "FJSP": [(3, 3), (4, 4), (6, 5)],
    "RCPSP": [(6, 2), (10, 3), (16, 3)],
    "JSPWT": [(3, 3), (5, 4), (6, 5)],
    "SDST": [(3, 3), (5, 3), (6, 4)],
}
B = 10


def schedule_end(f, I, v):
    if f == "RCPSP":
        return max(v[i] + I["d"][i] for i in v)
    if f == "FJSP":
        return check(f, I, v)[1]
    p = (lambda j, k: I["p"][j][k]) if f == "SDST" else (lambda j, k: I["jobs"][j][k][1])
    return max(v[j, k] + p(j, k) for j, k in v)


def main(f, si, a, z):
    n, m = SIZES[f][si]
    with open(f"../results/{f}_{si}_{a}.jsonl", "w") as out:
        for sd in range(a, z):
            I = gen(f, n, m, sd)
            ref = build(f, I)
            st, val, v, tr = solve(ref)
            assert st == "opt"
            C = schedule_end(f, I, v)
            probes = []
            modes = [("mixed", 1.25, B)]
            if si == 0:
                modes += [("nonneg", 1.25, B), ("mixed", 1.0, B), ("mixed", 2.0, B)]
            if si == 2:
                modes = []
            for mode, hf, nb in modes:
                r = random.Random(f"{f}{n}{m}{sd}{mode}{hf}")
                H = math.ceil(hf * C)
                for i in range(nb):
                    o = direction(f, ref, r, mode)
                    q = solve(ref, o, H)
                    probes.append((mode, hf, i, o, H, q))
            inj = []
            if si < 2:
                r = random.Random(f"inj{f}{n}{m}{sd}")
                H = math.ceil(1.25 * C)
                for i in range(B):
                    if i % 2 == 0:
                        q = solve(ref, direction(f, ref, r), H)
                        inj.append((1, "feasible", q[2] if q[0] == "opt" else None))
                    else:
                        inj.append((0, *negative(f, I, r, i // 2, H)))
            for kind, L in FAULTS[f].items():
                for x in L:
                    b = build(f, I, x)
                    st, vv, sol, t = solve(b)
                    rec = dict(
                        f=f,
                        si=si,
                        seed=sd,
                        fault=x,
                        kind=kind,
                        st=st,
                        t=t,
                        val_flag=st == "inf" or (st == "opt" and vv != val),
                    )
                    if sol:
                        cb, true = check(f, I, sol)
                        rec["sol_flag"] = bool(cb) or true != vv
                    else:
                        rec["sol_flag"] = st == "inf"
                    rec["probe"] = []
                    for mode, hf, i, o, H, q in probes:
                        w = solve(b, o, H)
                        dec = q[0] == "opt" and w[0] in ("opt", "inf")
                        rec["probe"].append(
                            (
                                mode,
                                hf,
                                i,
                                bool(dec and (w[0] == "inf" or w[1] != q[1])),
                                dec,
                                round(w[3], 5),
                            )
                        )
                    rec["inj"] = []
                    for lab, fam, s in inj:
                        if s is None:
                            rec["inj"].append((lab, fam, False, False, 0))
                            continue
                        w = solve(b, fix=s)
                        rec["inj"].append(
                            (lab, fam, (w[0] == "opt") != bool(lab), w[0] != "to", round(w[3], 5))
                        )
                    out.write(json.dumps(rec) + "\n")
            out.flush()


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
