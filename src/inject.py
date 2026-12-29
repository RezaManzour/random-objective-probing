"""Expert baseline: constraint injection (after Luo et al., arXiv:2606.04816), re-implemented for scheduling.
neg() returns a schedule that violates exactly one randomly chosen element of one constraint family.
"""

from itertools import combinations

from ortools.sat.python import cp_model

from models import check, disj

FAMS = {
    "JSP": ["prec", "noov"],
    "FJSP": ["prec", "noov"],
    "JSPWT": ["prec", "noov", "release"],
    "RCPSP": ["prec", "cap"],
    "SDST": ["prec", "noov", "setup"],
}


def neg(f, I, rng, fam, H, tl=10):
    n, m = I["n"], I["m"]
    M = cp_model.CpModel()
    A = {}
    if f == "RCPSP":
        S = {i: M.new_int_var(0, H, "") for i in range(n)}
        arcs = [(i, j) for i in range(n) for j in I["succ"][i]]
        el = q0 = None
        if fam == "prec":
            if not arcs:
                return None
            el = rng.choice(arcs)
        else:
            reach = {i: set(I["succ"][i]) for i in range(n)}
            for i in reversed(range(n)):
                for j in I["succ"][i]:
                    reach[i] |= reach[j]
            C = [
                (q, c)
                for q in range(m)
                for r in (2, 3)
                for c in combinations(range(n), r)
                if sum(I["dem"][i][q] for i in c) > I["cap"][q]
                and not any(b in reach[a] or a in reach[b] for a, b in combinations(c, 2))
                and all(sum(I["dem"][i][q] for i in c if i != x) <= I["cap"][q] for x in c)
            ]
            if not C:
                return None
            q0, el = rng.choice(C)
            for a, b in combinations(el, 2):
                M.add(S[a] < S[b] + I["d"][b])
                M.add(S[b] < S[a] + I["d"][a])
        for a in arcs:
            if a == el:
                M.add(S[a[1]] < S[a[0]] + I["d"][a[0]])
            else:
                M.add(S[a[1]] >= S[a[0]] + I["d"][a[0]])
        iv = [M.new_fixed_size_interval_var(S[i], I["d"][i], "") for i in range(n)]
        for q in range(m):
            if q != q0:
                M.add_cumulative(iv, [I["dem"][i][q] for i in range(n)], I["cap"][q])
        iface = S
    else:
        K = m if f == "SDST" else len(I["jobs"][0])  # operations per job
        S = {(j, k): M.new_int_var(0, H, "") for j in range(n) for k in range(K)}
        mach = {q: [] for q in range(m)}
        P = {}
        for j in range(n):
            for k in range(K):
                if f == "FJSP":
                    al = I["jobs"][j][k]
                    q = rng.choice(list(al))
                    P[j, k] = al[q]  # random valid assignment, then fixed
                    for u in al:
                        A["a", j, k, u] = int(u == q)
                elif f == "SDST":
                    q = k
                    P[j, k] = I["p"][j][k]
                else:
                    q, P[j, k] = I["jobs"][j][k]
                mach[q].append((j, k))
        pre = [((j, k), (j, k + 1)) for j in range(n) for k in range(K - 1)]
        prs = [(q, a, b) for q in mach for a, b in combinations(mach[q], 2) if a[0] != b[0]]
        g = (lambda q, a, b: I["setup"][q][a[0]][b[0]]) if f == "SDST" else (lambda q, a, b: 0)
        el = {
            "prec": pre,
            "noov": prs,
            "setup": prs,
            "release": [j for j in range(n) if f == "JSPWT" and I["r"][j] > 0],
        }[fam]
        if not el:
            return None
        el = rng.choice(el)
        for e in pre:
            if fam == "prec" and e == el:
                M.add(S[e[1]] < S[e[0]] + P[e[0]])
            else:
                M.add(S[e[1]] >= S[e[0]] + P[e[0]])
        for q in mach:
            for a, b in combinations(mach[q], 2):
                if fam in ("noov", "setup") and (q, a, b) == el:
                    if fam == "noov":
                        M.add(S[a] < S[b] + P[b])
                        M.add(S[b] < S[a] + P[a])
                    else:
                        if rng.random() < 0.5:
                            a, b = b, a
                        M.add(S[b] >= S[a] + P[a])
                        M.add(S[b] < S[a] + P[a] + g(q, a, b))
                else:
                    disj(M, S[a], S[a] + P[a], S[b], S[b] + P[b], g(q, a, b), g(q, b, a))
        if f == "JSPWT":
            for j in range(n):
                if fam == "release" and j == el:
                    M.add(S[j, 0] < I["r"][j])
                else:
                    M.add(S[j, 0] >= I["r"][j])
        iface = {("s",) + k: v for k, v in S.items()} if f == "FJSP" else S
    M.minimize(sum(rng.randint(-10, 10) * v for v in iface.values()))
    s = cp_model.CpSolver()
    s.parameters.num_workers = 1
    s.parameters.max_time_in_seconds = tl
    if s.solve(M) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    v = {k: s.value(x) for k, x in iface.items()}
    v.update(A)
    b = check(f, I, v)[0]
    want = {"noov": "setup" if f == "SDST" else "noov"}.get(fam, fam)
    assert b == {want}, (f, fam, b)
    return v


def negative(f, I, rng, k, H, tries=200):
    """Violating schedule for the k-th constraint family. A random element or machine assignment can be impossible
    within the horizon, so it is redrawn up to `tries` times; if a family allows no violation, the next family is used.
    """
    F = FAMS[f]
    for a in range(len(F)):
        fam = F[(k + a) % len(F)]
        for _ in range(tries):
            v = neg(f, I, rng, fam, H)
            if v is not None:
                return fam, v
    return F[k % len(F)], None
