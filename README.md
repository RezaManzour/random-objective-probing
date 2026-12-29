# Random-Objective Probing for Scheduling Models

Reza Manzour and Matin Shirazi, Islamic Azad University, Tehran, Iran

Code, data and raw results for the manuscript *"Random-Objective Probing for Detecting Silent Constraint Errors in Scheduling Models"* (prepared for IICAI 2027; not yet peer reviewed).

A generated scheduling model is often accepted because it reaches the known optimal value. A wrong model can pass this test. This repository measures how often that happens and tests a simple addition: give a trusted reference model and the candidate the same random linear objective over start times, and compare the optimal values.

## Quick start

Tested with Python 3.13 on Linux. `example.py`, `llm_transcribe.py` and `check_paper.py` were also run on Windows.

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

These commands recompute the reported numbers from the stored raw results. No GPU is needed.

To compare the paper with the raw results, put the Word file next to this README and run:

```
python check_paper.py ../IICAI2027_paper.docx
```

It recomputes 71 statements and table rows from `results/` and must end with `0 mismatches`. Without a file name it prints the recomputed values.

## Which command produces what

Run everything from `src/`.

| Paper item | Command |
|---|---|
| Tables III and IV, Fig. 1 numbers, ablation, solve times | `python analyze.py` |
| Significance tests, Table V, published JSP instances | `python stats.py` |
| Fig. 1 (run `analyze.py` first; written to `paper/fig1.png`) | `python figure.py` |
| Table VI, from the stored verdicts | `python llm_analyze.py` |
| Handwritten versions of the silent LLM errors | `python llm_transcribe.py` |
| Instance-level equivalence check | `python equiv.py` |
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
- `data/`: FT06 (Fisher and Thompson, 1963) and LA01 to LA10 (Lawrence, 1984), taken from [JSPLIB](https://github.com/tamy0612/JSPLIB)

Fields in `results/*.jsonl`: `f` family, `si` size (0 S, 1 M, 2 L), `seed`, `fault`, `kind`, `st` solver status, `t` time in s, `val_flag` value test rejects, `sol_flag` checker rejects, `probe` = [weights, horizon factor, index, rejects, decided, time], `inj` = [1 feasible / 0 violating, constraint family, rejects, usable, time].

## LLM study

The outputs come from the 4-bit Unsloth versions of Qwen2.5-Coder-7B-Instruct and Qwen2.5-Coder-14B-Instruct, run on Kaggle (Tesla T4) with `LLM_study_kaggle.ipynb`. A Colab version is included. The model revision was not recorded.

**Warning:** the files in `results/llm/` contain unreviewed generated code. `llm_study.py verify` executes such code. Run it only on a disposable machine. `llm_analyze.py`, `llm_transcribe.py` and `check_paper.py` do not execute it.

## Reproducibility and limits

All 7,290 main records were computed twice. The verdicts of value matching, the schedule checker and all probes were identical in 7,283 records; the other seven, all large instances, hit the solver time limit in the second run on a busier machine. The stored solve times of value matching and probes come from the first run. The injection records come from the second run, after a correction: impossible violations are now redrawn, while the first version skipped them, which put injection at a disadvantage.

Instances, faults and probes are seeded. Verdicts are reproducible as long as solves finish within the time limit; solve times vary by machine. The instances are small and synthetic, the LLM study covers two small models of one family, and passing all probes is evidence and not a proof of correctness.

## Use of AI

Generative AI tools were used in writing the code and in the analysis. The manuscript contains the full declaration.
