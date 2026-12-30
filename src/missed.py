"""The one case that 210 random probes missed: does any linear objective separate the two feasible sets?
A schedule y of the faulty model is taken that breaks the resource limit. A linear program looks for weights w with
w*y < w*x for all schedules x of the reference found so far; the reference is solved for w and its optimum is added.
If the program has no solution, y lies in the convex hull of reference schedules.
"""

import json
import math
import random
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from models import build, gen
from run import SIZES, schedule_end
from verify import direction, solve

f, si, x, sd = next(z for z in json.load(open("../results/more_probes.json")) if z[4] == 0)[:4]
I = gen(f, *SIZES[f][si], sd)
n, d, dem, cap = I["n"], I["d"], I["dem"], I["cap"]
ref = build(f, I)
H = math.ceil(1.25 * schedule_end(f, I, solve(ref)[2]))
trip = [
    c
    for c in combinations(range(n), 3)
    if any(
        sum(dem[i][q] for i in c) > cap[q]
        and all(sum(dem[i][q] for i in p) <= cap[q] for p in combinations(c, 2))
        for q in range(I["m"])
    )
]
print("case", f, si, x, sd, "horizon", H, "critical triples", len(trip))
r = random.Random(0)
SCALE = 10**4
REP = 50  # schedules per triple
inside = outside = 0
for c in trip:
    for rep in range(REP):
        b = build(f, I, x)
        for a, e in combinations(c, 2):
            b.model.add(b.iface[a] < b.iface[e] + d[e])
            b.model.add(b.iface[e] < b.iface[a] + d[a])
        y = solve(b, direction(f, ref, r), H)
        if y[2] is None:
            break  # the three activities cannot overlap within the horizon
        Y = np.array([y[2][i] for i in range(n)])
        X = []
        for it in range(400):
            if X:
                A = np.array([[*(Y - p), 1.0] for p in X])
                z = linprog(
                    [0] * n + [-1],
                    A_ub=A,
                    b_ub=np.zeros(len(X)),
                    bounds=[(-1, 1)] * n + [(None, 1)],
                )
                if z.x[-1] < 1e-7:
                    inside += 1
                    break
                w = [int(round(SCALE * a)) for a in z.x[:n]]
            else:
                w = [r.randint(-SCALE, SCALE) for _ in range(n)]
            q = solve(ref, dict(enumerate(w)), H)
            o = np.array([q[2][i] for i in range(n)])
            if np.dot(w, Y) < q[1]:
                print(c, "separating weights", w, "reference", q[1], "faulty", int(np.dot(w, Y)))
                outside += 1
                break
            X.append(o)
print("schedules of the faulty model only:", inside, "in the convex hull,", outside, "outside")
json.dump(
    dict(case=[f, si, x, sd], inside=inside, outside=outside), open("../results/missed.json", "w")
)
