"""Exact instance-level check for constraint faults that value matching and 10 probes missed: is there any schedule
within the horizon that the reference and the faulty model judge differently? (one-sided: each fault only relaxes or only tightens)
"""

import collections
import contextlib
import io
import json
import math

with contextlib.redirect_stdout(io.StringIO()):
    from analyze import *
from itertools import combinations

from ortools.sat.python import cp_model

from models import build, gen
from run import SIZES, schedule_end
from verify import solve


def differs(f, si, x, sd):
    n, m = SIZES[f][si]
    I = gen(f, n, m, sd)
    ref = build(f, I)
    _, _, v, _ = solve(ref)
    H = math.ceil(1.25 * schedule_end(f, I, v))
    b = build(f, I, x if x[0] == "U" else None)
    M, S = b.model, b.iface
    for s in S.values():
        M.add(s <= H)
    W = []

    def overlap(a, pa, c, pc, extra=()):
        w = M.new_bool_var("")
        M.add(a < c + pc).only_enforce_if(w)
        M.add(c < a + pa).only_enforce_if(w)
        for e in extra:
            M.add_implication(w, e)
        W.append(w)

    if f == "RCPSP":
        d, dem, cap = I["d"], I["dem"], I["cap"]
        if x[0] == "U":
            for i in range(n):
                for j in I["succ"][i]:
                    w = M.new_bool_var("")
                    M.add(S[j] < S[i] + d[i]).only_enforce_if(w)
                    W.append(w)
        if x == "O_disjunctive":
            for q in range(m):
                for a, c in combinations([i for i in range(n) if dem[i][q] > cap[q] // 2 - 1], 2):
                    overlap(S[a], d[a], S[c], d[c])
        else:
            for q in range(m):
                for a in range(n):
                    L = []
                    for c in range(n):
                        if c == a:
                            continue
                        u = M.new_bool_var("")
                        M.add(S[c] <= S[a]).only_enforce_if(u)
                        M.add(S[c] + d[c] > S[a]).only_enforce_if(u)
                        L.append(dem[c][q] * u)
                    w = M.new_bool_var("")
                    M.add(sum(L) + dem[a][q] > cap[q] - (x == "O_cap_minus1")).only_enforce_if(w)
                    W.append(w)
    else:
        assert x == "U_noov_last_machine"
        J = I["jobs"]
        q = m - 1
        ops = [
            (j, k)
            for j in range(n)
            for k in range(m)
            if (q in J[j][k] if f == "FJSP" else J[j][k][0] == q)
        ]
        for a, c in combinations(ops, 2):
            if f == "FJSP":
                overlap(
                    S[("s",) + a],
                    J[a[0]][a[1]][q],
                    S[("s",) + c],
                    J[c[0]][c[1]][q],
                    (S[("a",) + a + (q,)], S[("a",) + c + (q,)]),
                )
            else:
                overlap(S[a], J[a[0]][a[1]][1], S[c], J[c[0]][c[1]][1])
    M.add_bool_or(W) if W else M.add(0 == 1)
    s = cp_model.CpSolver()
    s.parameters.num_workers = 4
    s.parameters.max_time_in_seconds = 30
    M.clear_objective()
    return {
        cp_model.OPTIMAL: "differs",
        cp_model.FEASIBLE: "differs",
        cp_model.INFEASIBLE: "same",
    }.get(s.solve(M), "unknown")


if __name__ == "__main__":
    # sanity: every case that a probe did flag must come out as "differs"
    chk = [
        t
        for t in bad
        if t[0] == "RCPSP"
        and t[2]
        in (
            "U_cap_plus1",
            "U_pairwise_cap",
            "O_disjunctive",
            "O_cap_minus1",
            "U_prec_one_succ",
            "U_last_resource",
            "U_aggregate_cap",
            "U_prec_start",
        )
        or t[0] != "SDST"
        and t[2] == "U_noov_last_machine"
    ]
    print(
        "sanity",
        collections.Counter(
            differs(t[0], 0, t[2], s) for t in chk for s in seeds if any(P(D[t[0], 0, t[2], s]))
        ),
    )
    out = []
    for si in (0, 1):
        c = collections.Counter()
        for t in bad:
            if t[1] == "obj":
                continue
            for s in seeds:
                r = D[t[0], si, t[2], s]
                if not r["val_flag"] and not any(P(r)):
                    e = differs(t[0], si, t[2], s)
                    out.append((t[0], si, t[2], s, t[1], e))
                    c[t[2] if t[0] == "RCPSP" else t[0] + t[2], e] += 1
        print(si, c)
        print(
            {k: sum(v for (a, b), v in c.items() if b == k) for k in ("same", "differs", "unknown")}
        )
    json.dump(out, open("../results/equiv_check.json", "w"))
