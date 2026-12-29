import random
import sys

from models import *
from verify import *

sizes = {
    "JSP": [(3, 3), (5, 4), (8, 5)],
    "FJSP": [(3, 3), (4, 4), (6, 5)],
    "RCPSP": [(6, 2), (10, 3), (16, 3)],
    "JSPWT": [(3, 3), (5, 4), (6, 5)],
    "SDST": [(3, 3), (5, 3), (6, 4)],
}
f = sys.argv[1]
for n, m in sizes[f]:
    T = []
    P = []
    bad = 0
    eq = []
    for sd in range(3):
        I = gen(f, n, m, sd)
        b = build(f, I)
        st, z, v, t = solve(b)
        T.append(t)
        c = check(f, I, v)
        bad += bool(c[0]) or c[1] != z
        for e in FAULTS[f]["equiv"]:
            if solve(build(f, I, e))[1] != z:
                eq.append(e)
        H = int(1.25 * max(v[k] for k in startkeys(f, b))) + 20
        r = random.Random(1)
        for _ in range(2):
            o = direction(f, b, r)
            a = solve(b, o, H)
            P.append(a[3])
            if a[0] != "opt":
                print("to")
                continue
            bad += bool(check(f, I, a[2])[0])
            for e in FAULTS[f]["equiv"]:
                if solve(build(f, I, e), o, H)[1] != a[1]:
                    eq.append(e)
    print(
        f,
        n,
        m,
        "val %.3f" % max(T),
        "probe max %.2f" % max(P),
        "refbad",
        bad,
        "eqdiff",
        eq,
        flush=True,
    )
