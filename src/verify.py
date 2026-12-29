"""Verification procedures. Each returns verdicts plus solver-call and time accounting."""

import time

from ortools.sat.python import cp_model

TL = 20.0


def solve(b, obj=None, H=None, fix=None, seed=0, tl=TL, dur=None, incumbent=False):
    """incumbent=True: at the time limit, return the best schedule found instead of none."""
    M = b.model.clone() if (obj is not None or H is not None or fix is not None) else b.model
    # cloning keeps variable indices, so iface variables can be re-used through proto indices
    g = lambda v: M.get_int_var_from_proto_index(v.index)
    if H is not None:
        for k, v in b.iface.items():
            if dur is None or k in dur:
                M.add(g(v) <= H - (dur[k] if dur else 0))
    if fix is not None:
        for k, val in fix.items():
            M.add(g(b.iface[k]) == val)
        M.clear_objective()
    elif obj is not None:
        M.clear_objective()
        M.minimize(sum(w * g(b.iface[k]) for k, w in obj.items()))
    else:
        M.minimize(b.obj)
    s = cp_model.CpSolver()
    s.parameters.num_workers = 1
    s.parameters.random_seed = seed
    s.parameters.max_time_in_seconds = tl
    t = time.perf_counter()
    st = s.solve(M)
    t = time.perf_counter() - t
    if st == cp_model.OPTIMAL:
        val = None if fix is not None else round(s.objective_value)
        return (
            "opt",
            val,
            ({k: s.value(g(v)) if M is not b.model else s.value(v) for k, v in b.iface.items()}),
            t,
        )
    best = st == cp_model.FEASIBLE and incumbent
    return (
        {cp_model.INFEASIBLE: "inf", cp_model.FEASIBLE: "to", cp_model.UNKNOWN: "to"}.get(
            st, "err"
        ),
        None,
        {k: s.value(g(v)) for k, v in b.iface.items()} if best else None,
        t,
    )


def startkeys(f, b):
    return [k for k in b.iface if f != "FJSP" or k[0] == "s"]


def direction(f, b, rng, mode="mixed"):
    lo = 0 if mode == "nonneg" else -10
    return {k: rng.randint(lo, 10) for k in b.iface}
