"""Summary of the LLM study from results/llm/*/verdicts.json. A model counts as wrong if any test rejected it."""

import collections
import glob
import json
import os

R = []
for p in sorted(glob.glob("../results/llm/*/verdicts.json")):
    for r in json.load(open(p)):
        r["llm"] = "14B" if "14B" in p else "7B"
        r["id"] = os.path.basename(r["file"])[:-4]
        R.append(r)
OK = [r for r in R if r["status"] == "ok"]
TESTS = {
    "V": lambda v, c, p: v,
    "V+C": lambda v, c, p: v or c,
    "V+RP3": lambda v, c, p: v or any(p[:3]),
    "V+RP9": lambda v, c, p: v or any(p[:9]),
    "V+C+RP9": lambda v, c, p: v or c or any(p[:9]),
}


def summary(S):
    out = {}
    for k, f in TESTS.items():
        a = [[not f(v, c, p) for v, c, p in zip(r["value"], r["check"], r["probe"])] for r in S]
        out[k] = dict(
            pairs=sum(map(len, a)),
            accepted=sum(map(sum, a)),
            accepted_everywhere=sum(all(x) for x in a),
            accepted_somewhere=sum(any(x) for x in a),
        )
    return out


if __name__ == "__main__":
    print(collections.Counter((r["llm"], r["status"]) for r in R))
    print(collections.Counter((r["llm"], r["family"], r["status"] == "ok") for r in R))
    wrong = [r for r in OK if any(r["value"]) or any(r["check"]) or any(map(any, r["probe"]))]
    print("executable", len(OK), "wrong", len(wrong))
    for n, S in (
        ("all", OK),
        ("14B", [r for r in OK if r["llm"] == "14B"]),
        ("7B", [r for r in OK if r["llm"] == "7B"]),
    ):
        print(n, len(S), {k: tuple(v.values()) for k, v in summary(S).items()})
    sil = [(r["llm"], r["id"], i) for r in OK for i, v in enumerate(r["value"]) if not v]
    print("silent pairs", len(sil), collections.Counter(s[:2] for s in sil))
