"""Published JSP instances (JSPLIB mirror): objective matching / solution check, plus probes on FT06."""

import json
import math
import os
import random
import sys
import urllib.request

from models import *
from verify import *


def load(name):
    p = f"../data/{name}"
    if not os.path.exists(p):
        urllib.request.urlretrieve(
            f"https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/{name}", p
        )
    L = [l.split() for l in open(p) if l.strip() and l[0] != "#"]
    n, m = map(int, L[0])
    return dict(
        n=n,
        m=m,
        jobs=[[(int(r[2 * k]), int(r[2 * k + 1])) for k in range(m)] for r in L[1 : n + 1]],
    )


def one(name):
    I = load(name)
    ref = build("JSP", I)
    st, val, v, t = solve(ref, tl=60)
    C = val
    out = []
    r = random.Random(name)
    H = math.ceil(1.25 * C)
    P = []
    if name == "ft06":
        for i in range(5):
            o = direction("JSP", ref, r)
            P.append((o, solve(ref, o, H, tl=60)))
    for kind, L in FAULTS["JSP"].items():
        for x in L:
            b = build("JSP", I, x)
            s2, vv, sol, t2 = solve(b, tl=60)
            fl = s2 == "inf" or (s2 == "opt" and vv != val)
            c = check("JSP", I, sol) if sol else None
            pr = []
            for o, q in P:
                w = solve(b, o, H, tl=60)
                pr.append(
                    (
                        q[0] == "opt" and w[0] in ("opt", "inf") and w[1] != q[1],
                        w[0],
                        round(w[3], 2),
                        round(q[3], 2),
                    )
                )
            out.append(
                dict(
                    inst=name,
                    ref=val,
                    refst=st,
                    fault=x,
                    kind=kind,
                    st=s2,
                    val_flag=fl,
                    sol_flag=(bool(c[0]) or c[1] != vv) if c else s2 == "inf",
                    probe=pr,
                )
            )
    json.dump(out, open(f"../results/bench_{name}.json", "w"))


if __name__ == "__main__":
    one(sys.argv[1])
