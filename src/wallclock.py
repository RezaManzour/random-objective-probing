"""Preparation cost per instance: ten reference solves for probing, ten schedules for injection (same as in run.py).
The first solve of the reference, which both tests need, is not included.
"""

import json
import math
import random
import time
from multiprocessing import Pool

from inject import negative
from models import build, gen
from run import SIZES, schedule_end
from verify import direction, solve


def one(a):
    f, si, sd = a
    n, m = SIZES[f][si]
    I = gen(f, n, m, sd)
    ref = build(f, I)
    H = math.ceil(1.25 * schedule_end(f, I, solve(ref)[2]))
    r = random.Random(f"{f}{n}{m}{sd}mixed1.25")
    t = time.perf_counter()
    for _ in range(10):
        solve(ref, direction(f, ref, r), H)
    t_probe = time.perf_counter() - t
    r = random.Random(f"inj{f}{n}{m}{sd}")
    t = time.perf_counter()
    for i in range(10):
        if i % 2 == 0:
            solve(ref, direction(f, ref, r), H)
        else:
            negative(f, I, r, i // 2, H)
    t_inj = time.perf_counter() - t
    return dict(f=f, si=si, seed=sd, probe=round(t_probe, 5), inj=round(t_inj, 5))


if __name__ == "__main__":
    with Pool(3) as p:
        res = p.map(one, [(f, si, s) for si in (0, 1) for f in SIZES for s in range(30)])
    json.dump(res, open("../results/wallclock.json", "w"))
