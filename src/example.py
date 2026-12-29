"""Finds and verifies the two-job illustration used in the paper."""

import math
import random

from models import *
from verify import *

best = None
for s in range(4000):
    r = random.Random(s)
    I = dict(
        n=2,
        m=2,
        jobs=[
            [(0, r.randint(1, 4)), (1, r.randint(1, 4))],
            [(1, r.randint(1, 4)), (0, r.randint(1, 4))],
        ],
    )
    a, b = build("JSP", I), build("JSP", I, "U_noov_last_machine")
    C = solve(a)
    D = solve(b)
    if C[1] != D[1]:
        continue
    H = math.ceil(1.25 * C[1])
    for _ in range(6):
        w = {k: r.randint(-3, 3) for k in a.iface}
        x = solve(a, w, H)
        y = solve(b, w, H)
        if x[1] != y[1]:
            c = (sum(map(abs, w.values())), sum(p for j in I["jobs"] for _, p in j))
            if best is None or c < best[0]:
                best = (c, I["jobs"], C[1], H, w, x[1:3], y[1:3], check("JSP", I, D[2]))
                print(best)
