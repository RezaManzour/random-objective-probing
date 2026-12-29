"""Bootstrap intervals for the "all" rows of Table V: ten probes against ten injection checks."""

import contextlib
import io
import json

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    from stats import D, J, P, bad, seeds


def table5(si, draws=4000, seed=7):
    """Return {name: (estimate, low, high)} in percent; faults and instances are resampled."""
    ec = json.load(open("../results/equiv_check.json"))
    same = {(e[0], e[2], e[3]) for e in ec if e[1] == si and e[5] == "same"}
    faults = [t for t in bad if t[1] != "obj"]
    m = np.zeros((len(faults), len(seeds), 3))  # silent and real, exposed by probes, by injection
    for a, t in enumerate(faults):
        for b, s in enumerate(seeds):
            r = D[t[0], si, t[2], s]
            if not r["val_flag"] and (t[0], t[2], s) not in same:
                m[a, b] = 1, any(P(r)[:10]), any(J(r)[:10])

    def rates(x):
        n, p, i = x.sum((0, 1))
        return [100 * p / n, 100 * i / n, 100 * (p - i) / n]

    g = np.random.default_rng(seed)
    k, n = len(faults), len(seeds)
    boot = [rates(m[g.integers(0, k, k)][:, g.integers(0, n, n)]) for _ in range(draws)]
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return dict(zip(("probes", "injection", "difference"), zip(rates(m), low, high)))


if __name__ == "__main__":
    for si, name in enumerate("SM"):
        for k, v in table5(si).items():
            print(name, k, "%.1f [%.1f, %.1f]" % v)
