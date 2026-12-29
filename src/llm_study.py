"""Study with formulations written by real LLMs.
generate: python llm_study.py generate --model <hf id> --n 20 --batch 5     (needs a GPU)
verify:   python llm_study.py verify                                        (CPU)
selftest: python llm_study.py selftest                                      (CPU, hand-written candidates)
Generated code runs in a subprocess with a time limit. Use a disposable machine such as Colab only.
"""

import argparse
import copy
import json
import math
import os
import random
import re
import subprocess
import sys

COMMON = """Write Python code using ortools.sat.python.cp_model (CP-SAT). Define exactly one function
def build(inst):
that creates a cp_model.CpModel and returns the tuple (model, starts, objective). objective is a linear expression to be MINIMISED. Do not call model.minimize, do not solve, do not print.
starts is a dict whose values are the IntVar objects themselves. Every start variable must have the domain 0..inst["horizon"]; this horizon is large enough for every purpose.
Return only one Python code block, without explanations. """
DESC = {
    "JSP": """Job shop. inst["n"] jobs, inst["m"] machines. inst["jobs"][j] is the ordered list of (machine, duration) operations of job j.
Operations of a job are processed in the given order, each only after the previous one has finished. A machine processes one operation at a time, without interruption.
Minimise the completion time of the last job. starts maps (j,k) to the start variable of operation k of job j.""",
    "JSPWT": """Job shop with release and due dates. inst["n"] jobs, inst["m"] machines. inst["jobs"][j] is the ordered list of (machine, duration) operations of job j.
Operations of a job are processed in the given order, each only after the previous one has finished. No operation of job j may start before inst["r"][j]. A machine processes one operation at a time.
The tardiness of job j is how much its completion exceeds inst["d"][j] (zero if it is on time). Minimise the sum over jobs of inst["w"][j] times tardiness. starts maps (j,k) to the start variable of operation k of job j.""",
    "FJSP": """Flexible job shop. inst["n"] jobs, inst["m"] machines. inst["jobs"][j][k] is a dict machine -> duration of the machines able to process operation k of job j.
Each operation is assigned to exactly one of its machines. Operations of a job are processed in order, each only after the previous one has finished. A machine processes one operation at a time.
Minimise the completion time of the last job. starts maps ("s",j,k) to the start variable of operation k of job j and ("a",j,k,q) to a Boolean variable that is 1 when machine q is chosen.""",
    "RCPSP": """Resource-constrained project scheduling. inst["n"] activities with durations inst["d"][i]; inst["succ"][i] lists the activities that can start only after i has finished.
There are inst["m"] renewable resources; resource q has capacity inst["cap"][q] and activity i uses inst["dem"][i][q] units of it during its whole execution. At no time may the total use exceed the capacity.
Minimise the project completion time. starts maps i to the start variable of activity i.""",
    "SDST": """Flow shop with sequence-dependent setups. inst["n"] jobs visit machines 0..inst["m"]-1 in that order; job j needs inst["p"][j][q] on machine q and starts there only after finishing on machine q-1.
A machine processes one job at a time; between job a and a later job b on machine q at least inst["setup"][q][a][b] time units must pass after a finishes. The job order may differ between machines.
Minimise the completion time of the last job. starts maps (j,q) to the start variable of job j on machine q.""",
}
OUT = "../results/llm"


def generate(a):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    lm = AutoModelForCausalLM.from_pretrained(a.model, device_map={"": 0})
    out = f"{OUT}/{a.model.split('/')[-1]}"
    os.makedirs(out, exist_ok=True)
    json.dump(
        dict(
            model=a.model,
            commit=getattr(lm.config, "_commit_hash", None),
            n=a.n,
            batch=a.batch,
            temperature=a.temp,
            top_p=0.95,
            max_new_tokens=1400,
            seed="1000+first index of batch",
            torch=torch.__version__,
            transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(0),
            prompts={f: COMMON + t for f, t in DESC.items()},
        ),
        open(f"{out}/config.json", "w"),
        indent=1,
    )
    for f, t in DESC.items():
        x = tok(
            tok.apply_chat_template(
                [{"role": "user", "content": COMMON + t}],
                add_generation_prompt=True,
                tokenize=False,
            ),
            return_tensors="pt",
            add_special_tokens=False,
        ).to("cuda")
        for i in range(0, a.n, a.batch):
            k = min(a.batch, a.n - i)
            if all(os.path.exists(f"{out}/{f}_{j}.txt") for j in range(i, i + k)):
                continue
            torch.manual_seed(1000 + i)
            o = lm.generate(
                **x,
                max_new_tokens=1400,
                do_sample=True,
                temperature=a.temp,
                top_p=0.95,
                num_return_sequences=k,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
            for j in range(k):
                open(f"{out}/{f}_{i + j}.txt", "w").write(
                    tok.decode(o[j, x["input_ids"].shape[1] :], skip_special_tokens=True)
                )
            print(a.model, f, i + k, "/", a.n, flush=True)


def code(t):
    c = re.search(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", t, re.S)
    return c.group(1) if c else t


def judge(f, path, k, b):
    """k unseen small instances; on each: value test, checker, b probes. True = rejected, None = undecided."""
    from ortools.sat.python import cp_model

    from models import Built, build, check, gen, horizon
    from run import SIZES, schedule_end
    from verify import direction, solve

    r = dict(file=path, family=f, status="ok", value=[], check=[], probe=[])
    ns = {}
    try:
        exec(compile(code(open(path).read()), path, "exec"), ns)
        fn = ns["build"]
    except Exception as e:
        return dict(r, status="no_code", err=repr(e)[:200])
    for sd in range(1000, 1000 + k):
        I = gen(f, *SIZES[f][0], sd)
        ref = build(f, I)
        _, val, v, _ = solve(ref)
        J = copy.deepcopy(I)
        J["horizon"] = 2 * horizon(f, I) + 20
        try:
            M, S, ob = fn(J)
            ok = (
                isinstance(S, dict)
                and set(S) == set(ref.iface)
                and all(isinstance(x, cp_model.IntVar) for x in S.values())
            )
            if not ok:
                return dict(r, status="interface")
            c = Built(M, S, ob)
            st, vv, sol, _ = solve(c)
        except Exception as e:
            return dict(r, status="crash", err=repr(e)[:200])
        if st == "err":
            return dict(r, status="invalid_model")
        r["value"].append(None if st == "to" else st == "inf" or vv != val)
        if sol:
            q = check(f, I, sol)
            r["check"].append(bool(q[0]) or q[1] != vv)
        else:
            r["check"].append(None if st == "to" else True)
        H = math.ceil(1.25 * schedule_end(f, I, v))
        g = random.Random(sd)
        L = []
        for _ in range(b):
            o = direction(f, ref, g)
            q = solve(ref, o, H)
            w = solve(c, o, H)
            L.append(None if q[0] != "opt" or w[0] not in ("opt", "inf") else w[1] != q[1])
        r["probe"].append(L)
    return r


def verify(a):
    from concurrent.futures import ThreadPoolExecutor

    P = sorted(os.path.join(p, x) for p, _, F in os.walk(a.dir) for x in F if x.endswith(".txt"))

    def one(p):
        f = os.path.basename(p).split("_")[0]
        try:
            q = subprocess.run(
                [sys.executable, __file__, "one", "--file", p, "--family", f],
                capture_output=True,
                text=True,
                timeout=300,
            )
            return (
                json.loads(q.stdout.strip().splitlines()[-1])
                if q.returncode == 0
                else dict(file=p, family=f, status="crash", err=q.stderr[-200:])
            )
        except subprocess.TimeoutExpired:
            return dict(file=p, family=f, status="timeout")
        except Exception as e:
            return dict(file=p, family=f, status="crash", err=repr(e)[:200])

    with ThreadPoolExecutor(os.cpu_count()) as ex:
        out = list(ex.map(one, P))
    json.dump(out, open(f"{a.dir}/verdicts.json", "w"), indent=1)
    report(out)
    return out


def report(out):
    print(
        f"{'model / family':48}{'n':>4}{'runs':>6}{'wrong':>7} | accepted although wrong, mean over instances (%): value, +checker, +3 probes, +10 probes"
    )
    G = {}
    for r in out:
        m = os.path.basename(os.path.dirname(r["file"]))
        G.setdefault((m, r["family"]), []).append(r)
        G.setdefault((m, "ALL"), []).append(r)
    for key, R in sorted(G.items()):
        ok = [r for r in R if r["status"] == "ok"]
        W = [r for r in ok if any(r["value"]) or any(r["check"]) or any(any(p) for p in r["probe"])]
        A = [
            (not v, not v and not c, not v and not any(p[:3]), not v and not any(p))
            for r in W
            for v, c, p in zip(r["value"], r["check"], r["probe"])
        ]
        print(
            f"{' / '.join(key):48}{len(R):4}{len(ok):6}{len(W):7} |",
            *(f"{100 * sum(x) / len(x):6.1f}" for x in zip(*A)),
        )


SELF = {
    "JSP_ok": """from ortools.sat.python import cp_model
def build(inst):
    m=cp_model.CpModel(); s={}; H=inst['horizon']
    for j,job in enumerate(inst['jobs']):
        for k,(q,p) in enumerate(job):
            s[j,k]=m.new_int_var(0,H,'')
            if k: m.add(s[j,k]>=s[j,k-1]+job[k-1][1])
    for a in s:
        for b in s:
            if a<b and a[0]!=b[0] and inst['jobs'][a[0]][a[1]][0]==inst['jobs'][b[0]][b[1]][0]:
                y=m.new_bool_var(''); m.add(s[b]>=s[a]+inst['jobs'][a[0]][a[1]][1]).only_enforce_if(y); m.add(s[a]>=s[b]+inst['jobs'][b[0]][b[1]][1]).only_enforce_if(~y)
    C=m.new_int_var(0,2*H,''); [m.add(C>=s[j,len(job)-1]+job[-1][1]) for j,job in enumerate(inst['jobs'])]
    return m,s,C""",
    "RCPSP_ok": """from ortools.sat.python import cp_model
def build(inst):
    m=cp_model.CpModel(); n=inst['n']; s={i:m.NewIntVar(0,inst['horizon'],'') for i in range(n)}
    iv=[m.NewIntervalVar(s[i],inst['d'][i],s[i]+inst['d'][i],'') for i in range(n)]
    for i in range(n):
        for j in inst['succ'][i]: m.Add(s[j]>=s[i]+inst['d'][i])
    for q in range(inst['m']): m.AddCumulative(iv,[inst['dem'][i][q] for i in range(n)],inst['cap'][q])
    C=m.NewIntVar(0,2*inst['horizon'],''); m.AddMaxEquality(C,[s[i]+inst['d'][i] for i in range(n)])
    return m,s,C""",
    "SDST_ok": """from ortools.sat.python import cp_model
def build(inst):
    m=cp_model.CpModel(); n=inst['n']; M=inst['m']; p=inst['p']; H=inst['horizon']
    s={(j,q):m.new_int_var(0,H,'') for j in range(n) for q in range(M)}
    for j in range(n):
        for q in range(M-1): m.add(s[j,q+1]>=s[j,q]+p[j][q])
    for q in range(M):
        for a in range(n):
            for b in range(a+1,n):
                y=m.new_bool_var(''); m.add(s[b,q]>=s[a,q]+p[a][q]+inst['setup'][q][a][b]).only_enforce_if(y); m.add(s[a,q]>=s[b,q]+p[b][q]+inst['setup'][q][b][a]).only_enforce_if(~y)
    C=m.new_int_var(0,3*H,''); [m.add(C>=s[j,M-1]+p[j][M-1]) for j in range(n)]
    return m,s,C""",
    "JSPWT_ok": """from ortools.sat.python import cp_model
def build(inst):
    m=cp_model.CpModel(); H=inst['horizon']; s={}; mc={}
    for j,job in enumerate(inst['jobs']):
        for k,(q,p) in enumerate(job):
            s[j,k]=m.new_int_var(0,H,''); mc.setdefault(q,[]).append(m.new_fixed_size_interval_var(s[j,k],p,''))
            m.add(s[j,k]>=(s[j,k-1]+job[k-1][1] if k else inst['r'][j]))
    for v in mc.values(): m.add_no_overlap(v)
    T=[]
    for j,job in enumerate(inst['jobs']):
        t=m.new_int_var(0,2*H,''); m.add_max_equality(t,[0,s[j,len(job)-1]+job[-1][1]-inst['d'][j]]); T.append(inst['w'][j]*t)
    return m,s,sum(T)""",
    "FJSP_ok": """from ortools.sat.python import cp_model
def build(inst):
    m=cp_model.CpModel(); H=inst['horizon']; S={}; mc={}; ends=[]
    for j,job in enumerate(inst['jobs']):
        prev=None
        for k,alt in enumerate(job):
            s=m.new_int_var(0,H,''); e=m.new_int_var(0,2*H,''); S['s',j,k]=s
            for q,p in alt.items():
                a=m.new_bool_var(''); S['a',j,k,q]=a; mc.setdefault(q,[]).append(m.new_optional_interval_var(s,p,e,a,''))
            m.add_exactly_one([S['a',j,k,q] for q in alt])
            if prev is not None: m.add(s>=prev)
            prev=e
        ends.append(prev)
    for v in mc.values(): m.add_no_overlap(v)
    C=m.new_int_var(0,2*H,''); m.add_max_equality(C,ends)
    return m,S,C""",
}
SELF["JSP_missing"] = SELF["JSP_ok"].replace(
    "==inst['jobs'][b[0]][b[1]][0]:", "==inst['jobs'][b[0]][b[1]][0]!=2:"
)
SELF["SDST_permutation"] = (
    SELF["SDST_ok"]
    .replace(
        "    for q in range(M):\n        for a in range(n):",
        "    Y={}\n    for q in range(M):\n        for a in range(n):",
    )
    .replace("y=m.new_bool_var('');", "y=Y.setdefault((a,b),m.new_bool_var(''));")
)
SELF["JSP_syntax"] = "def build(inst:"


def selftest(a):
    a.dir = "../results/llm_selftest/handwritten"
    os.makedirs(a.dir, exist_ok=True)
    for k, c in SELF.items():
        open(f"{a.dir}/{k}.txt", "w").write("```python\n" + c + "\n```")
    out = {os.path.basename(r["file"])[:-4]: r for r in verify(a)}
    rej = lambda r: any(r["value"]) or any(r["check"]) or any(any(p) for p in r["probe"])
    for k, r in out.items():
        print(
            k,
            r["status"],
            (
                "rejected"
                if r["status"] == "ok" and rej(r)
                else "accepted"
                if r["status"] == "ok"
                else r.get("err")
            ),
        )
    assert (
        all(r["status"] == "ok" and not rej(r) for k, r in out.items() if k.endswith("_ok"))
        and rej(out["JSP_missing"])
        and rej(out["SDST_permutation"])
        and out["JSP_syntax"]["status"] == "no_code"
    )
    print("SELF-TEST PASSED")


if __name__ == "__main__":
    A = argparse.ArgumentParser()
    A.add_argument("cmd", choices=["generate", "verify", "selftest", "one"])
    A.add_argument("--model")
    A.add_argument("--n", type=int, default=20)
    A.add_argument("--batch", type=int, default=5)
    A.add_argument("--temp", type=float, default=0.7)
    A.add_argument("--dir", default=OUT)
    A.add_argument("--file")
    A.add_argument("--family")
    a = A.parse_args()
    if a.cmd == "one":
        print(json.dumps(judge(a.family, a.file, 10, 10)))
    else:
        globals()[a.cmd](a)
