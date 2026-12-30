"""Equal time instead of equal calls (post hoc): for every constraint fault that passes the value test and really differs
from the reference, the ten probes of the main experiment are timed again, and the injection checks go on until they have
used the same solve time on the candidate (at most CAP checks). The cost of preparing schedules is not counted for
injection, as the reference solves are not counted for probing; both can be stored and reused.
Order, random numbers and first ten checks are those of run.py.
"""

import contextlib
import io
import json
import math
import random
from multiprocessing import Pool

from inject import negative
from models import build, gen
from run import SIZES, schedule_end
from verify import direction, solve

CAP = 1000


def one(c):
    f, si, sd, faults = c
    n, m = SIZES[f][si]
    I = gen(f, n, m, sd)
    ref = build(f, I)
    _, _, v, _ = solve(ref)
    H = math.ceil(1.25 * schedule_end(f, I, v))
    r = random.Random(f"{f}{n}{m}{sd}mixed1.25")
    P = [(o, solve(ref, o, H)) for o in (direction(f, ref, r) for _ in range(10))]
    r = random.Random(f"inj{f}{n}{m}{sd}")
    pool = []

    def schedule(i):
        while len(pool) <= i:
            k = len(pool)
            if k % 2 == 0:
                pool.append((1, solve(ref, direction(f, ref, r), H)[2]))
            else:
                pool.append((0, negative(f, I, r, k // 2, H)[1]))
        return pool[i]

    out = []
    for x in faults:
        b = build(f, I, x)
        solve(b, P[0][0], H)  # warm-up
        pt = [(w[1] != q[1], w[3]) for o, q in P for w in [solve(b, o, H)]]
        total, used, hits = sum(t for _, t in pt), 0.0, []
        for i in range(CAP):
            lab, s = schedule(i)
            if s is not None:
                w = solve(b, fix=s)
                used += w[3]
                hits.append(((w[0] == "opt") != bool(lab), used))
            if used >= total and i >= 9:
                break
        first = next((i for i, h in enumerate(hits) if h[0]), None)
        out.append(
            dict(
                f=f,
                si=si,
                seed=sd,
                fault=x,
                probe=[bool(h) for h, _ in pt],
                probe_t=[round(t, 6) for _, t in pt],
                checks=len(hits),
                inj_t=round(used, 6),
                first=first,
                first_t=None if first is None else round(hits[first][1], 6),
            )
        )
    return out


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        from stats import D, bad, ec, seeds
    todo = []
    same = {tuple(e[:4]) for e in ec if e[5] == "same"}
    for si in (0, 1):
        for f in SIZES:
            for s in seeds:
                F = [
                    t[2]
                    for t in bad
                    if t[0] == f
                    and t[1] != "obj"
                    and not D[f, si, t[2], s]["val_flag"]
                    and (f, si, t[2], s) not in same
                ]
                if F:
                    todo.append((f, si, s, F))
    with Pool(3) as p:
        res = [x for l in p.imap_unordered(one, todo, chunksize=1) for x in l]
    res.sort(key=lambda x: (x["si"], x["f"], x["seed"], x["fault"]))
    json.dump(res, open("../results/budget.json", "w"))
