import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "axes.titlelocation": "left",
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    }
)
O, _ = pickle.load(open("../results/summary.pkl", "rb"))
B = (1, 2, 4, 6, 8, 10)
fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True, layout="constrained")
S = {
    "value": ("#6B6B6B", ":", "s", "V: value matching"),
    "check": ("#B35900", "--", "^", "V+C: + schedule checker"),
    "inj": ("#2A7F9E", "-.", "D", "V+I: + constraint injection"),
    "rop": ("#3B2A8C", "-", "o", "V+RP: + random probes"),
}


def line(a, k, m, flat=False):
    c, ls, mk, l = S[k]
    q = [O["rq2", 0, m, 1 if flat else b] for b in B]
    a.plot(
        B,
        [x[0] for x in q],
        color=c,
        ls=ls,
        marker=mk,
        ms=3.8,
        lw=1.7 if k == "rop" else 1.1,
        label=l,
    )
    if k == "rop":
        a.fill_between(B, [x[1] for x in q], [x[2] for x in q], color=c, alpha=0.13, lw=0)


for k, m, fl in (
    ("value", "value", 1),
    ("check", "check", 1),
    ("inj", "inj", 0),
    ("rop", "rop", 0),
):
    line(ax[0], k, m, fl)
for k, m in (("value", "value"), ("check", "check"), ("inj", "injm"), ("rop", "ropm")):
    line(ax[1], k, m)
ax[0].set_title("(a) All calls on one fixed instance", loc="left")
ax[1].set_title("(b) Fresh instances: a new one per call or pair of calls", loc="left")
for a in ax:
    a.set_ylim(66, 101)
    a.set_yticks([70, 80, 90, 100])
    a.set_ylabel("Faults detected (%)")
    a.grid(axis="y", color="#E3E3E3", lw=0.5)
    a.set_axisbelow(True)
ax[1].set_xlabel("Candidate solver calls per model")
ax[1].set_xticks(B)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncols=2, columnspacing=1.2, handlelength=2.6)
os.makedirs("../paper", exist_ok=True)
fig.savefig("../paper/fig1.png", dpi=600)
