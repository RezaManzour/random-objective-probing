"""Independent check of the LLM verdicts without running generated code: the silent formulations, found by reading,
are written by hand, compared with the recorded verdicts, and tested further (injection, larger sizes, exact difference check).
"""

import glob
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor

from ortools.sat.python import cp_model

from inject import negative
from models import Built, build, check, gen, horizon
from run import SIZES, schedule_end
from verify import direction, solve


def hand(f, I, kind):
    H = 2 * horizon(f, I) + 20
    M = cp_model.CpModel()
    n = I["n"]
    if (
        f == "RCPSP"
    ):  # resource constraints written on Booleans that are never linked to the start times
        S = {i: M.new_int_var(0, H, "") for i in range(n)}
        [M.add(S[j] >= S[i] + I["d"][i]) for i in range(n) for j in I["succ"][i]]
        C = M.new_int_var(0, H, "")
        [M.add(C >= S[i] + I["d"][i]) for i in range(n)]
        return Built(M, S, C)
    if f == "SDST":  # jobs forced into index order on every machine
        p = I["p"]
        m = I["m"]
        S = {(j, q): M.new_int_var(0, H, "") for j in range(n) for q in range(m)}
        [M.add(S[j, q] >= S[j, q - 1] + p[j][q - 1]) for j in range(n) for q in range(1, m)]
        [
            M.add(S[b, q] >= S[a, q] + p[a][q] + I["setup"][q][a][b])
            for q in range(m)
            for a in range(n)
            for b in range(a + 1, n)
        ]
        C = M.new_int_var(0, H, "")
        [M.add(C >= S[j, m - 1] + p[j][m - 1]) for j in range(n)]
        return Built(M, S, C)
    J = I["jobs"]
    m = I["m"]
    S = {(j, k): M.new_int_var(0, H, "") for j in range(n) for k in range(m)}
    [M.add(S[j, k] >= S[j, k - 1] + J[j][k - 1][1]) for j in range(n) for k in range(1, m)]
    for q in range(m):
        o = [(j, k) for j in range(n) for k in range(m) if J[j][k][0] == q]
        if kind == "order":
            [M.add(S[b] >= S[a] + J[a[0]][a[1]][1]) for a in o for b in o if a[0] < b[0]]
        else:
            M.add_no_overlap([M.new_fixed_size_interval_var(S[a], J[a[0]][a[1]][1], "") for a in o])
    return Built(
        M, S, S[n - 1, m - 1] + J[n - 1][m - 1][1]
    )  # completion of the job with the last index only


def test(a):
    f, kind, si, sd = a
    I = gen(f, *SIZES[f][si], sd)
    ref = build(f, I)
    _, val, v, _ = solve(ref)
    c = hand(f, I, kind)
    st, vv, sol, _ = solve(c)
    r = dict(f=f, kind=kind, si=si, seed=sd, st=st, V=st == "inf" or vv != val)
    q = check(f, I, sol) if sol else None
    r["C"] = bool(q[0]) or q[1] != vv if q else True
    H = math.ceil(1.25 * schedule_end(f, I, v))
    g = random.Random(sd)
    r["P"] = []
    if si < 2:
        for _ in range(10):
            o = direction(f, ref, g)
            q = solve(ref, o, H)
            w = solve(c, o, H)
            r["P"].append(None if q[0] != "opt" or w[0] not in ("opt", "inf") else w[1] != q[1])
        g = random.Random(f"inj{f}{si}{sd}")
        r["I"] = []
        for i in range(10):
            s = (
                solve(ref, direction(f, ref, g), H)[2]
                if i % 2 == 0
                else negative(f, I, g, i // 2, H)[1]
            )
            r["I"].append(False if s is None else (solve(c, fix=s)[0] == "opt") != (i % 2 == 0))
    if f == "RCPSP" and si < 2:  # can any schedule within the horizon violate a capacity?
        b = hand(f, I, kind)
        M, S = b.model, b.iface
        [M.add(x <= H) for x in S.values()]
        W = []
        for q in range(I["m"]):
            for x in range(I["n"]):
                L = []
                for y in range(I["n"]):
                    if y != x:
                        u = M.new_bool_var("")
                        M.add(S[y] <= S[x]).only_enforce_if(u)
                        M.add(S[y] + I["d"][y] > S[x]).only_enforce_if(u)
                        L.append(I["dem"][y][q] * u)
                w = M.new_bool_var("")
                M.add(sum(L) + I["dem"][x][q] > I["cap"][q]).only_enforce_if(w)
                W.append(w)
        M.add_bool_or(W)
        s = cp_model.CpSolver()
        s.parameters.num_workers = 1
        s.parameters.max_time_in_seconds = 60
        r["differs"] = {
            cp_model.OPTIMAL: True,
            cp_model.FEASIBLE: True,
            cp_model.INFEASIBLE: False,
        }.get(s.solve(M))
    return r


if __name__ == "__main__":
    T = [
        (f, k, si, sd)
        for f, k in (("RCPSP", ""), ("SDST", "order"), ("JSP", "order"), ("JSP", "lastjob"))
        for si in (0, 1, 2)
        for sd in range(1000, 1010)
    ]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        R = list(ex.map(test, T))
    json.dump(R, open("../results/llm_transcribed.json", "w"), indent=0)
    V = {}
    for p in glob.glob("../results/llm/*/verdicts.json"):
        for r in json.load(open(p)):
            V["14B" if "14B" in p else "7B", os.path.basename(r["file"])[:-4]] = r
    for f, k, ids in (
        (
            "RCPSP",
            "",
            [("14B", f"RCPSP_{i}") for i in (1, 11, 14, 15)]
            + [("7B", "RCPSP_18"), ("7B", "RCPSP_19")],
        ),
        ("SDST", "order", [("14B", "SDST_0"), ("14B", "SDST_1"), ("7B", "SDST_14")]),
        ("JSP", "order", [("14B", "JSP_8")]),
        ("JSP", "lastjob", [("14B", "JSP_17")]),
    ):
        L = [r for r in R if (r["f"], r["kind"], r["si"]) == (f, k, 0)]
        for i in ids:
            v = V[i]
            print(
                i,
                "V same",
                v["value"] == [r["V"] for r in L],
                "P same",
                v["probe"] == [r["P"] for r in L],
                "C differing",
                sum(x != r["C"] for x, r in zip(v["check"], L)),
            )
        for si in (0, 1, 2):
            L = [r for r in R if (r["f"], r["kind"], r["si"]) == (f, k, si)]
            print(
                f,
                k,
                "size",
                si,
                "of 10: V",
                sum(r["V"] for r in L),
                "C",
                sum(r["C"] for r in L),
                *(
                    (
                        "V+P9",
                        sum(r["V"] or any(r["P"][:9]) for r in L),
                        "V+I9",
                        sum(r["V"] or any(r["I"][:9]) for r in L),
                        "differs",
                        [r.get("differs") for r in L],
                    )
                    if si < 2
                    else ()
                ),
                [r["st"] for r in L if r["st"] != "opt"],
            )
