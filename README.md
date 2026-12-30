# Random-Objective Probing for Scheduling Models

[![CI](https://github.com/RezaManzour/random-objective-probing/actions/workflows/ci.yml/badge.svg)](https://github.com/RezaManzour/random-objective-probing/actions/workflows/ci.yml)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](https://www.python.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Solver: OR-Tools CP-SAT 9.15](https://img.shields.io/badge/solver-OR--Tools%20CP--SAT%209.15-orange)](https://developers.google.com/optimization)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Reza Manzour and Matin Shirazi, Islamic Azad University, Tehran, Iran

Code, data and raw results for the manuscript *"Random-Objective Probing for Detecting Silent Constraint Errors in Scheduling Models"* (prepared for IICAI 2027; not yet peer reviewed).

A generated scheduling model is often accepted because it reaches the known optimal value. A wrong model can pass this test. This repository measures how often that happens and tests a simple addition: give a trusted reference model and the candidate the same random linear objective over start times, and compare the optimal values.

## Main results

| Question | Result |
|---|---|
| Faulty models accepted by value matching on one instance | 24.3% (small), 14.6% (medium), 8.8% (large) |
| Silent constraint errors exposed by ten random probes | 94.6% on small and on medium instances |
| The same errors exposed by constraint injection (our implementation, ten checks) | 78.7% (small), 63.2% (medium) |
| The same errors at equal solve time instead of equal calls | injection 98.1% and 97.5%, probing 94.6% (differences not clearly above zero) |
| The same at equal total time, preparation counted, one candidate per instance | injection 85.3% and 73.2%, probing 94.6% |
| Silent constraint errors exposed by three probes at the largest size | 144 of 152 |
| 39 silent constraint errors on 20 published FJSP instances (three probes, ten injection checks) | probing 31, injection 29, checker 7 |
| 13 silent constraint errors on 11 published JSP instances | probing 3 (29 of 33 reference probes hit the 60 s limit), injection 7, checker 7 |
| Correct rewrites rejected | none |
| Ten fresh instances instead of one | no significant average difference from repeating the value and schedule checks |

![Detection rate against the number of solver calls](docs/fig1.png)

*Detection of the 66 faults on small instances. V: value matching, C: schedule checker, I: constraint injection, RP: random probing.*

## Quick start

Every push runs the tests on Linux and Windows with Python 3.12 and 3.13.

```
git clone https://github.com/RezaManzour/random-objective-probing
cd random-objective-probing
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd src
python analyze.py
python stats.py
python llm_analyze.py
```

With [uv](https://docs.astral.sh/uv/) the same works without creating an environment by hand, for example `uv run --directory src python analyze.py`.

These commands recompute the reported numbers from the stored raw results. No GPU is needed.

To compare the paper with the raw results, put the Word file next to this README and run:

```
python check_paper.py ../IICAI2027_paper.docx
```

It recomputes 102 statements and table rows from `results/` and must end with `0 mismatches`. Without a file name it prints the recomputed values.

## Tests

```
python -m unittest discover tests
```

The tests take a few seconds. They check the reference models against the independent checker, check that correct rewrites are never rejected, reproduce the example of the paper and ten published FJSP optima, and solve all faults on one small instance per family again to compare the verdicts with the stored ones.

## Which command produces what

Run everything from `src/`.

| Paper item | Command |
|---|---|
| Tables III and IV, Fig. 1 numbers, ablation, solve times | `python analyze.py` |
| Significance tests, Table V, main results on published JSP instances | `python stats.py` |
| Intervals for the comparisons in Table V and at equal solve time | `python table5_ci.py` |
| Injection with the solve time of ten probes (about 8 minutes on 3 cores; depends on timing) | `python budget.py` |
| Preparation time of probes and injected schedules (30 s) | `python wallclock.py` |
| The one case that 210 probes missed | `python missed.py` |
| Fig. 1 (run `analyze.py` first; written to `paper/fig1.png`) | `python figure.py` |
| Table VI, from the stored verdicts | `python llm_analyze.py` |
| Handwritten versions of the silent LLM errors | `python llm_transcribe.py` |
| Instance-level equivalence check | `python equiv.py` |
| Differences when one family is left out | `python sensitivity.py` |
| Value test, checker, probes and injection on 31 published instances (up to an hour; finished instances in `results/published.json` are kept) | `python published.py` |
| Three probes at the largest size (about 10 minutes on 3 cores) | `python large.py` |
| Weight-range ablation | `python weights.py` |
| 200 extra probes on the missed cases | `python more.py` |
| Two-job example | `python example.py` |
| Sanity test of the reference models and rewrites | `python smoke.py JSP` (or another family; can take several minutes) |
| All raw results of the main and benchmark experiments | `sh ../run_all.sh` (about 25 minutes of CPU time for the main part) |

## Contents

- `src/models.py`: instance generators, reference models, 66 seeded faults, 15 correct rewrites, independent schedule checker
- `src/verify.py`: solver wrapper and random probes
- `src/inject.py`: our own scheduling version of constraint injection, after [arXiv:2606.04816](https://arxiv.org/abs/2606.04816); it is not the original code
- `src/llm_study.py`: generation and verification of formulations written by LLMs
- `results/`: raw records; `results/llm/`: the 200 LLM outputs with settings, prompts and verdicts
- `tests/`: fast checks, also run by GitHub Actions
- `data/`: FT06 (Fisher and Thompson, 1963) and LA01 to LA10 (Lawrence, 1984), taken from [JSPLIB](https://github.com/tamy0612/JSPLIB); `data/fattahi/`: 20 flexible job shop instances of Fattahi et al. (2007), taken from [PyJobShop/instances](https://github.com/PyJobShop/instances) (MIT, license included)

Fields in `results/*.jsonl`: `f` family, `si` size (0 S, 1 M, 2 L), `seed`, `fault`, `kind`, `st` solver status, `t` time in s, `val_flag` value test rejects, `sol_flag` checker rejects, `probe` = [weights, horizon factor, index, rejects, decided, time], `inj` = [1 feasible / 0 violating, constraint family, rejects, usable, time].

## LLM study

The outputs come from the 4-bit Unsloth versions of Qwen2.5-Coder-7B-Instruct and Qwen2.5-Coder-14B-Instruct, run on Kaggle (Tesla T4) with `LLM_study_kaggle.ipynb`. A Colab version is included. The model revision was not recorded.

**Warning:** the files in `results/llm/` contain unreviewed generated code. `llm_study.py verify` executes such code. Run it only on a disposable machine. `llm_analyze.py`, `llm_transcribe.py` and `check_paper.py` do not execute it.

## Reproducibility and limits

All 7,290 main records were computed twice. The verdicts of value matching, the schedule checker and all probes were identical in 7,283 records; the other seven, all large instances, hit the solver time limit in the second run on a busier machine. The stored solve times of value matching and probes come from the first run. The injection records come from the second run, after a correction: impossible violations are now redrawn, while the first version skipped them, which put injection at a disadvantage.

Instances, faults and probes are seeded. Verdicts are reproducible as long as solves finish within the time limit; solve times vary by machine. Most instances are small and synthetic, probes often reach the time limit on job shops with ten or more jobs, the LLM study covers two small models of one family, and passing all probes is evidence and not a proof of correctness.

## Citation

Please cite this repository with the data in [CITATION.cff](CITATION.cff) (button "Cite this repository" on GitHub).

## License

The code and our results are released under the [MIT License](LICENSE). The published instances in `data/` come from the cited sources, and the generated code in `results/llm/` is included as research data.

## Use of AI

Generative AI tools were used in writing the code and in the analysis. The manuscript contains the full declaration.
