"""Cases that 10 probes missed although the instance really differs: 200 further probes each."""

import json
import math
import random
from multiprocessing import Pool

from models import *
from run import SIZES, schedule_end
from verify import *


def f1(c):
    f, si, x, s, k, _ = c
    I = gen(f, *SIZES[f][si], s)
    ref = build(f, I)
    _, _, v, _ = solve(ref)
    H = math.ceil(1.25 * schedule_end(f, I, v))
    b = build(f, I, x)
    r = random.Random(f"more{c}")
    h = 0
    for i in range(200):
        o = direction(f, ref, r)
        q = solve(ref, o, H)
        w = solve(b, o, H)
        h += q[0] == "opt" and w[0] in ("opt", "inf") and w[1] != q[1]
    return c[:4] + [h]


if __name__ == "__main__":
    L = [c for c in json.load(open("../results/equiv_check.json")) if c[5] == "differs"]
    with Pool(4) as p:
        o = p.map(f1, L, chunksize=1)
    json.dump(o, open("../results/more_probes.json", "w"))
    print(o)
    print(
        len(o),
        "still missed",
        sum(x[4] == 0 for x in o),
        "S/M missed",
        [sum(x[4] == 0 and x[1] == i for x in o) for i in (0, 1)],
    )
