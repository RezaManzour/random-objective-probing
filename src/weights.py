"""Weight-range ablation: silent constraint errors that truly differ on the instance, 10 fresh probes per range W."""

import contextlib
import io
import json
import math
import random
from multiprocessing import Pool

from models import *
from run import SIZES, schedule_end
from verify import *


def f1(c):
    f, si, x, s, k = c
    I = gen(f, *SIZES[f][si], s)
    ref = build(f, I)
    v = solve(ref)[2]
    H = math.ceil(1.25 * schedule_end(f, I, v))
    b = build(f, I, x)
    o = []
    for W in (1, 10, 100):
        r = random.Random(f"W{W}{f}{si}{s}")
        h = []
        for i in range(10):
            w = {q: r.randint(-W, W) for q in ref.iface}
            a = solve(ref, w, H)
            z = solve(b, w, H)
            assert a[0] == "opt" and z[0] in ("opt", "inf")
            h.append(z[1] != a[1])
        o.append(h)
    return c + [o]


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        from analyze import *
    same = {tuple(e[:4]) for e in json.load(open("../results/equiv_check.json")) if e[5] == "same"}
    L = [
        [t[0], si, t[2], s, t[1]]
        for si in (0, 1)
        for t in bad
        if t[1] != "obj"
        for s in seeds
        if not D[t[0], si, t[2], s]["val_flag"] and (t[0], si, t[2], s) not in same
    ]
    with Pool(4) as p:
        out = p.map(f1, L, chunksize=4)
    json.dump(out, open("../results/weights.json", "w"))
    for si in (0, 1):
        q = [o for o in out if o[1] == si]
        print(
            si,
            len(q),
            {
                W: [round(100 * np.mean([any(o[5][i][:b]) for o in q]), 1) for b in (1, 3, 10)]
                for i, W in enumerate((1, 10, 100))
            },
        )
