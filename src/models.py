"""Reference scheduling models, seeded single faults and equivalent rewrites (CP-SAT).

Every builder returns Built(model, iface, obj): `iface` maps semantic keys to the
interface variables shared by any faithful model (start times; machine choices for FJSP).
fault=None is the reference. Names starting with 'E_' are equivalent rewrites (controls).
"""

import random
from dataclasses import dataclass
from itertools import combinations

from ortools.sat.python import cp_model


@dataclass
class Built:
    model: object
    iface: dict
    obj: object


FAULTS = {
    "JSP": dict(
        under=[
            "U_prec_last",
            "U_prec_first",
            "U_prec_start",
            "U_noov_last_machine",
            "U_noov_last_job",
            "U_noov_adjacent",
        ],
        over=["O_nowait", "O_job_order", "O_gap1", "O_bigM"],
        obj=["B_cmax_last_job", "B_cmax_start", "B_sum_completion"],
        equiv=["E_pairwise", "E_redundant", "E_cmax_all"],
    ),
    "FJSP": dict(
        under=[
            "U_prec_last",
            "U_prec_first",
            "U_prec_start",
            "U_noov_last_machine",
            "U_noov_last_job",
            "U_prec_min_duration",
        ],
        over=["O_nowait", "O_drop_alternative", "O_gap1", "O_balance", "O_max_duration"],
        obj=["B_cmax_last_job", "B_cmax_start", "B_sum_completion"],
        equiv=["E_pairwise", "E_redundant", "E_cmax_all"],
    ),
    "RCPSP": dict(
        under=[
            "U_prec_one_succ",
            "U_prec_start",
            "U_last_resource",
            "U_cap_plus1",
            "U_pairwise_cap",
            "U_aggregate_cap",
        ],
        over=["O_cap_minus1", "O_gap1", "O_disjunctive", "O_index_order"],
        obj=["B_cmax_last_act", "B_cmax_start", "B_sum_completion"],
        equiv=["E_redundant", "E_transitive", "E_time_table"],
    ),
    "JSPWT": dict(
        under=[
            "U_release_ignored",
            "U_release_last_op",
            "U_prec_last",
            "U_prec_start",
            "U_noov_last_machine",
            "U_noov_last_job",
        ],
        over=["O_nowait", "O_due_as_deadline", "O_gap1", "O_edd_order"],
        obj=["B_unweighted", "B_lateness", "B_cmax"],
        equiv=["E_pairwise", "E_redundant", "E_tard_max"],
    ),
    "SDST": dict(
        under=[
            "U_setup_ignored",
            "U_setup_first_machine",
            "U_setup_next_index",
            "U_prec_last",
            "U_prec_start",
            "U_setup_transposed",
        ],
        over=["O_permutation", "O_setup_max", "O_nowait", "O_setup_in_flow"],
        obj=["B_cmax_last_job", "B_cmax_start", "B_sum_completion"],
        equiv=["E_redundant", "E_cmax_all", "E_optional_literals"],
    ),
}
KIND = {
    f: {"U": "omitted", "O": "spurious", "B": "objective", "E": "equiv"}[f[0]]
    for d in FAULTS.values()
    for v in d.values()
    for f in v
}


# ---------- instances -------------------------------------------------------
def gen(family, n, m, seed):
    r = random.Random(f"{family}-{n}-{m}-{seed}")
    if family in ("JSP", "JSPWT"):
        jobs = []
        for _ in range(n):
            ms = list(range(m))
            r.shuffle(ms)
            jobs.append([(k, r.randint(1, 20)) for k in ms])
        I = dict(n=n, m=m, jobs=jobs)
        if family == "JSPWT":
            tot = [sum(p for _, p in j) for j in jobs]
            I["r"] = [r.randint(0, 20) for _ in range(n)]
            I["d"] = [I["r"][j] + int(tot[j] * r.uniform(1.0, 1.6)) for j in range(n)]
            I["w"] = [r.randint(1, 5) for _ in range(n)]
        return I
    if family == "FJSP":
        jobs = [
            [
                {k: r.randint(1, 20) for k in r.sample(range(m), r.randint(1, min(3, m)))}
                for _ in range(m)
            ]
            for _ in range(n)
        ]
        return dict(n=n, m=m, jobs=jobs)
    if family == "RCPSP":  # n activities, m resources
        d = [r.randint(1, 10) for _ in range(n)]
        dem = [[r.randint(0, 5) for _ in range(m)] for _ in range(n)]
        cap = [max(max(dem[i][k] for i in range(n)), r.randint(6, 9)) for k in range(m)]
        succ = [[] for _ in range(n)]
        for j in range(1, n):
            for i in r.sample(range(j), min(j, r.randint(0, 2))):
                succ[i].append(j)
        return dict(n=n, m=m, d=d, dem=dem, cap=cap, succ=succ)
    if family == "SDST":
        p = [[r.randint(1, 20) for _ in range(m)] for _ in range(n)]
        st = []
        for _ in range(m):
            s = [[0 if a == b else r.randint(1, 10) for b in range(n)] for a in range(n)]
            for k in range(n):
                for a in range(n):
                    for b in range(n):
                        s[a][b] = min(s[a][b], s[a][k] + s[k][b])
            st.append(s)
        return dict(n=n, m=m, p=p, setup=st)


def horizon(f, I):
    if f == "JSP":
        return sum(p for j in I["jobs"] for _, p in j)
    if f == "JSPWT":
        return max(I["r"]) + sum(p for j in I["jobs"] for _, p in j)
    if f == "FJSP":
        return sum(max(o.values()) for j in I["jobs"] for o in j)
    if f == "RCPSP":
        return sum(I["d"])
    return sum(map(sum, I["p"])) + sum(max(map(max, s)) for s in I["setup"]) * I["n"]


def disj(M, sa, ea, sb, eb, ga=0, gb=0, name=""):
    y = M.new_bool_var("y" + name)
    M.add(sb >= ea + ga).only_enforce_if(y)
    M.add(sa >= eb + gb).only_enforce_if(y.Not())
    return y


# ---------- builders ----------------------------------------------------------
def build(f, I, fault=None):
    H = 2 * horizon(f, I) + 20
    M = cp_model.CpModel()
    return {"JSP": _jsp, "JSPWT": _jsp, "FJSP": _fjsp, "RCPSP": _rcpsp, "SDST": _sdst}[f](
        f, I, fault, H, M
    )


def _jsp(f, I, x, H, M):
    n, m, J = I["n"], I["m"], I["jobs"]
    wt = f == "JSPWT"
    S = {(j, k): M.new_int_var(0, H, f"s{j}_{k}") for j in range(n) for k in range(m)}
    E = {jk: S[jk] + J[jk[0]][jk[1]][1] for jk in S}
    for j in range(n):
        for k in range(m - 1):
            if (x == "U_prec_last" and k == m - 2) or (x == "U_prec_first" and k == 0):
                continue
            a, b = (j, k), (j, k + 1)
            if x == "U_prec_start":
                M.add(S[b] >= S[a])
            elif x == "O_nowait":
                M.add(S[b] == E[a])
            elif x == "O_gap1":
                M.add(S[b] >= E[a] + 1)
            else:
                M.add(S[b] >= E[a])
        if wt and x != "U_release_ignored":
            M.add(S[j, m - 1 if x == "U_release_last_op" else 0] >= I["r"][j])
    for q in range(m):
        if x == "U_noov_last_machine" and q == m - 1:
            continue
        ops = [(j, k) for j in range(n) for k in range(m) if J[j][k][0] == q]
        if x == "U_noov_last_job":
            ops = [o for o in ops if o[0] != n - 1]
        if x in ("E_pairwise", "U_noov_adjacent"):
            for a, b in combinations(ops, 2):
                if x == "U_noov_adjacent" and b[0] != a[0] + 1:
                    continue
                disj(M, S[a], E[a], S[b], E[b])
        elif x == "O_bigM":  # big-M set to the machine load instead of a horizon
            B = sum(J[j][k][1] for j, k in ops)
            for a, b in combinations(ops, 2):
                y = M.new_bool_var("")
                M.add(E[a] <= S[b] + B * (1 - y))
                M.add(E[b] <= S[a] + B * y)
        else:
            M.add_no_overlap(
                [M.new_fixed_size_interval_var(S[o], J[o[0]][o[1]][1], "") for o in ops]
            )
        if x in ("O_job_order", "O_edd_order"):
            key = (lambda o: (I["d"][o[0]], o[0])) if x == "O_edd_order" else (lambda o: o[0])
            so = sorted(ops, key=key)
            for a, b in zip(so, so[1:]):
                M.add(S[b] >= E[a])
        if x == "E_redundant":
            M.add_cumulative(
                [M.new_fixed_size_interval_var(S[o], J[o[0]][o[1]][1], "") for o in ops],
                [1] * len(ops),
                1,
            )
    if x == "E_redundant":
        for j in range(n):
            for k in range(m - 2):
                M.add(S[j, k + 2] >= S[j, k] + J[j][k][1] + J[j][k + 1][1])
    last = {j: E[j, m - 1] for j in range(n)}
    if wt and x != "B_cmax":
        if x == "O_due_as_deadline":
            for j in range(n):
                M.add(last[j] <= I["d"][j] + max(0, 0))
        T = []
        for j in range(n):
            t = M.new_int_var(-H if x == "B_lateness" else 0, 2 * H, f"t{j}")
            if x == "E_tard_max":
                M.add_max_equality(t, [0, last[j] - I["d"][j]])
            else:
                M.add(t >= last[j] - I["d"][j])
            T.append(t if x == "B_unweighted" else I["w"][j] * t)
        return Built(M, S, sum(T))
    if x == "B_sum_completion":
        return Built(M, S, sum(last.values()))
    C = M.new_int_var(0, 2 * H, "C")
    for j in range(n):
        if x == "B_cmax_last_job" and j == n - 1:
            continue
        if x == "E_cmax_all":
            for k in range(m):
                M.add(C >= E[j, k])
        else:
            M.add(C >= (S[j, m - 1] if x == "B_cmax_start" else last[j]))
    return Built(M, S, C)


def _fjsp(f, I, x, H, M):
    n, m, J = I["n"], I["m"], I["jobs"]
    K = len(J[0])  # operations per job
    S = {}
    E = {}
    A = {}
    IV = {q: [] for q in range(m)}
    for j in range(n):
        for k in range(K):
            s = M.new_int_var(0, H, "")
            alts = J[j][k]
            S[j, k] = s
            for q in alts:
                A[j, k, q] = M.new_bool_var("")
            if x == "O_drop_alternative" and len(alts) > 1:
                M.add(A[j, k, list(alts)[-1]] == 0)
            M.add_exactly_one([A[j, k, q] for q in alts])
            e = sum(p * A[j, k, q] for q, p in alts.items())
            E[j, k] = s + (
                min(alts.values())
                if x == "U_prec_min_duration"
                else max(alts.values())
                if x == "O_max_duration"
                else e
            )
            for q, p in alts.items():
                IV[q].append((j, k, p))
    true_end = {
        jk: S[jk] + sum(p * A[jk[0], jk[1], q] for q, p in J[jk[0]][jk[1]].items()) for jk in S
    }
    for j in range(n):
        for k in range(K - 1):
            if (x == "U_prec_last" and k == K - 2) or (x == "U_prec_first" and k == 0):
                continue
            a, b = (j, k), (j, k + 1)
            if x == "U_prec_start":
                M.add(S[b] >= S[a])
            elif x == "O_nowait":
                M.add(S[b] == E[a])
            elif x == "O_gap1":
                M.add(S[b] >= E[a] + 1)
            else:
                M.add(S[b] >= E[a])
    for q in range(m):
        if x == "U_noov_last_machine" and q == m - 1:
            continue
        ops = [o for o in IV[q] if not (x == "U_noov_last_job" and o[0] == n - 1)]
        if x == "E_pairwise":
            for a, b in combinations(ops, 2):
                y = M.new_bool_var("")
                z = [A[a[0], a[1], q], A[b[0], b[1], q]]
                M.add(S[b[:2]] >= S[a[:2]] + a[2]).only_enforce_if([y] + z)
                M.add(S[a[:2]] >= S[b[:2]] + b[2]).only_enforce_if([y.Not()] + z)
        else:
            iv = [
                M.new_optional_fixed_size_interval_var(S[o[:2]], o[2], A[o[0], o[1], q], "")
                for o in ops
            ]
            M.add_no_overlap(iv)
            if x == "E_redundant":
                M.add_cumulative(iv, [1] * len(iv), 1)
        if x == "O_balance":
            M.add(sum(A[j, k, q] for j, k, _ in IV[q]) <= -(-n * K // m))
    iface = {**{("s",) + k: v for k, v in S.items()}, **{("a",) + k: v for k, v in A.items()}}
    last = (
        [true_end[j, K - 1] for j in range(n)]
        if x not in ("U_prec_min_duration", "O_max_duration")
        else [E[j, K - 1] for j in range(n)]
    )
    if x == "B_sum_completion":
        return Built(M, iface, sum(last))
    C = M.new_int_var(0, 2 * H, "C")
    for j in range(n):
        if x == "B_cmax_last_job" and j == n - 1:
            continue
        if x == "E_cmax_all":
            for k in range(K):
                M.add(C >= E[j, k])
        else:
            M.add(C >= (S[j, K - 1] if x == "B_cmax_start" else last[j]))
    if x == "E_redundant":
        for q in range(m):
            M.add(C >= sum(p * A[j, k, q] for j, k, p in IV[q]))
    return Built(M, iface, C)


def _rcpsp(f, I, x, H, M):
    n, m, d, dem, cap, succ = (I[k] for k in ("n", "m", "d", "dem", "cap", "succ"))
    S = {i: M.new_int_var(0, H, f"s{i}") for i in range(n)}
    iv = [M.new_fixed_size_interval_var(S[i], d[i], "") for i in range(n)]
    for i in range(n):
        for c, j in enumerate(succ[i]):
            if x == "U_prec_one_succ" and c > 0:
                continue
            if x == "U_prec_start":
                M.add(S[j] >= S[i])
            elif x == "O_gap1":
                M.add(S[j] >= S[i] + d[i] + 1)
            else:
                M.add(S[j] >= S[i] + d[i])
    if x == "E_transitive":
        for i in range(n):
            for j in succ[i]:
                for l in succ[j]:
                    M.add(S[l] >= S[i] + d[i] + d[j])
    if x == "O_index_order":
        for i in range(n - 1):
            M.add(S[i + 1] >= S[i])
    if x == "U_aggregate_cap":
        M.add_cumulative(iv, [sum(dem[i]) for i in range(n)], sum(cap))
    else:
        for q in range(m):
            if x == "U_last_resource" and q == m - 1:
                continue
            D = [dem[i][q] for i in range(n)]
            c = cap[q] + (x == "U_cap_plus1") - (x == "O_cap_minus1")
            if x == "U_pairwise_cap":
                for a, b in combinations(range(n), 2):
                    if D[a] + D[b] > c:
                        disj(M, S[a], S[a] + d[a], S[b], S[b] + d[b])
            elif x == "O_disjunctive":
                M.add_no_overlap([iv[i] for i in range(n) if D[i] > cap[q] // 2 - 1])
            elif x == "E_time_table":  # capacity enforced at every activity start
                for a in range(n):
                    L = []
                    for b in range(n):
                        if a == b or D[b] == 0:
                            continue
                        u, v, w = (M.new_bool_var("") for _ in range(3))
                        M.add(S[b] <= S[a]).only_enforce_if(u)
                        M.add(S[b] > S[a]).only_enforce_if(u.Not())
                        M.add(S[b] + d[b] > S[a]).only_enforce_if(v)
                        M.add(S[b] + d[b] <= S[a]).only_enforce_if(v.Not())
                        M.add_bool_or([u.Not(), v.Not(), w])
                        L.append(D[b] * w)
                    M.add(sum(L) + D[a] <= c)
            else:
                M.add_cumulative(iv, D, c)
            if x == "O_disjunctive":
                M.add_cumulative(iv, D, c)
            if x == "E_redundant":
                for a, b in combinations(range(n), 2):
                    if D[a] + D[b] > c:
                        disj(M, S[a], S[a] + d[a], S[b], S[b] + d[b])
    if x == "B_sum_completion":
        return Built(M, S, sum(S[i] + d[i] for i in range(n)))
    C = M.new_int_var(0, 2 * H, "C")
    for i in range(n):
        if x == "B_cmax_last_act" and i == n - 1:
            continue
        M.add(C >= S[i] + (0 if x == "B_cmax_start" else d[i]))
    return Built(M, S, C)


def _sdst(f, I, x, H, M):
    n, m, p, st = I["n"], I["m"], I["p"], I["setup"]
    S = {(j, q): M.new_int_var(0, H, f"s{j}_{q}") for j in range(n) for q in range(m)}
    for j in range(n):
        for q in range(m - 1):
            if x == "U_prec_last" and q == m - 2:
                continue
            e = S[j, q] + p[j][q]
            if x == "U_prec_start":
                M.add(S[j, q + 1] >= S[j, q])
            elif x == "O_nowait":
                M.add(S[j, q + 1] == e)
            elif x == "O_setup_in_flow":
                M.add(S[j, q + 1] >= e + min(st[q + 1][a][j] for a in range(n) if a != j))
            else:
                M.add(S[j, q + 1] >= e)
    Y = {}
    for q in range(m):
        for a, b in combinations(range(n), 2):
            ga, gb = st[q][a][b], st[q][b][a]
            if (
                x == "U_setup_ignored"
                or (x == "U_setup_first_machine" and q > 0)
                or (x == "U_setup_next_index" and b != a + 1)
            ):
                ga = gb = 0
            if x == "U_setup_transposed":
                ga, gb = gb, ga
            if x == "O_setup_max":
                ga = gb = max(ga, gb)
            if x == "E_optional_literals":
                u, v = M.new_bool_var(""), M.new_bool_var("")
                M.add_bool_or([u, v])
                M.add(S[b, q] >= S[a, q] + p[a][q] + ga).only_enforce_if(u)
                M.add(S[a, q] >= S[b, q] + p[b][q] + gb).only_enforce_if(v)
            else:
                Y[q, a, b] = disj(M, S[a, q], S[a, q] + p[a][q], S[b, q], S[b, q] + p[b][q], ga, gb)
            if x == "O_permutation" and q > 0:
                M.add(Y[q, a, b] == Y[0, a, b])
        if x == "E_redundant":
            M.add_no_overlap(
                [M.new_fixed_size_interval_var(S[j, q], p[j][q], "") for j in range(n)]
            )
    if x == "B_sum_completion":
        return Built(M, S, sum(S[j, m - 1] + p[j][m - 1] for j in range(n)))
    C = M.new_int_var(0, 2 * H, "C")
    for j in range(n):
        if x == "B_cmax_last_job" and j == n - 1:
            continue
        for q in range(m) if x == "E_cmax_all" else [m - 1]:
            M.add(C >= S[j, q] + (0 if x == "B_cmax_start" else p[j][q]))
    return Built(M, S, C)


# ---------- independent checker (plain Python, no solver) --------------------
def check(f, I, v):
    """v: iface key -> value. Returns (set of violated families, true objective)."""
    bad = set()
    n, m = I["n"], I["m"]

    def ov(L, name, gap=None):
        for (sa, ea, a), (sb, eb, b) in combinations(L, 2):
            if gap is None:
                ok = ea <= sb or eb <= sa
            else:
                ok = ea + gap[a][b] <= sb or eb + gap[b][a] <= sa
            if not ok:
                bad.add(name)

    if f in ("JSP", "JSPWT", "FJSP"):
        J = I["jobs"]
        K = len(J[0])  # operations per job
        mc = {q: [] for q in range(m)}
        end = {}
        for j in range(n):
            for k in range(K):
                if f == "FJSP":
                    q = [q for q in J[j][k] if v["a", j, k, q]]
                    if len(q) != 1:
                        bad.add("assign")
                        q = q or [next(iter(J[j][k]))]
                    q = q[0]
                    p = J[j][k][q]
                    s = v["s", j, k]
                else:
                    q, p = J[j][k]
                    s = v[j, k]
                end[j, k] = s + p
                mc[q].append((s, s + p, j))
                if k and s < end[j, k - 1]:
                    bad.add("prec")
                if f == "JSPWT" and k == 0 and s < I["r"][j]:
                    bad.add("release")
        for q in mc:
            ov(mc[q], "noov")
        L = [end[j, K - 1] for j in range(n)]
        return bad, (
            sum(I["w"][j] * max(0, L[j] - I["d"][j]) for j in range(n)) if f == "JSPWT" else max(L)
        )
    if f == "RCPSP":
        d = I["d"]
        for i in range(n):
            for j in I["succ"][i]:
                if v[j] < v[i] + d[i]:
                    bad.add("prec")
        for q in range(m):
            for a in range(n):
                if (
                    sum(I["dem"][b][q] for b in range(n) if v[b] <= v[a] < v[b] + d[b])
                    > I["cap"][q]
                ):
                    bad.add("cap")
        return bad, max(v[i] + d[i] for i in range(n))
    p = I["p"]
    for j in range(n):
        for q in range(m - 1):
            if v[j, q + 1] < v[j, q] + p[j][q]:
                bad.add("prec")
    for q in range(m):
        ov([(v[j, q], v[j, q] + p[j][q], j) for j in range(n)], "setup", I["setup"][q])
    return bad, max(v[j, m - 1] + p[j][m - 1] for j in range(n))
