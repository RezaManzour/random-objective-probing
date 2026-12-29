"""Leave-one-family-out differences between random probing and the other tests. usage: python sensitivity.py"""

import contextlib
import io

with contextlib.redirect_stdout(io.StringIO()):
    from stats import *
FAMS = sorted({t[0] for t in bad})
LOFO = {}
for si in (0, 1):
    for a, b, ca, cb in (
        ("rop", "check", 10, 1),
        ("rop", "inj", 10, 10),
        ("ropm", "check", 10, 10),
        ("ropm", "injm", 10, 10),
    ):
        A, B = DM[si, a, ca].astype(float), DM[si, b, cb].astype(float)
        for f in FAMS:
            k = np.array([t[0] != f for t in bad])
            d = (A - B)[k]
            LOFO[si, a, b, f] = (
                *boot(d),
                wilcoxon(d.mean(1), zero_method="zsplit").pvalue,
                100 * (A - B)[~k].mean(),
            )
if __name__ == "__main__":
    for k, v in LOFO.items():
        print(*k[:3], "without", k[3], "%.1f [%.1f, %.1f] p=%.2g | this family alone %.1f" % v)
