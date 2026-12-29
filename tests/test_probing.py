"""Fast checks of the models and tests. usage (from the repository root): python -m unittest discover tests"""

import collections
import glob
import json
import math
import os
import random
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
os.chdir(SRC)
sys.path.insert(0, SRC)
from models import FAULTS, build, check, gen
from published import load_fjsp
from run import SIZES, schedule_end
from verify import direction, solve

FAMILIES = list(FAULTS)


def stored(f, si, seed):
    for path in glob.glob(f"../results/{f}_{si}_*.jsonl"):
        with open(path) as file:
            for line in file:
                r = json.loads(line)
                if r["seed"] == seed:
                    yield r


class TestModels(unittest.TestCase):
    def test_number_of_faults(self):
        k = collections.Counter()
        for kinds in FAULTS.values():
            for kind, names in kinds.items():
                k[kind] += len(names)
        self.assertEqual(k, dict(under=30, over=21, obj=15, equiv=15))

    def test_reference_schedules_pass_the_independent_checker(self):
        for f in FAMILIES:
            for seed in range(3):
                inst = gen(f, *SIZES[f][0], seed)
                status, value, schedule, _ = solve(build(f, inst))
                errors, objective = check(f, inst, schedule)
                self.assertEqual((status, bool(errors), objective), ("opt", False, value))

    def test_correct_rewrites_are_never_rejected(self):
        for f in FAMILIES:
            inst = gen(f, *SIZES[f][0], 0)
            ref = build(f, inst)
            _, value, schedule, _ = solve(ref)
            horizon = math.ceil(1.25 * schedule_end(f, inst, schedule))
            rng = random.Random(0)
            weights = [direction(f, ref, rng) for _ in range(3)]
            for name in FAULTS[f]["equiv"]:
                rewrite = build(f, inst, name)
                self.assertEqual(solve(rewrite)[1], value)
                for w in weights:
                    self.assertEqual(solve(rewrite, w, horizon)[1], solve(ref, w, horizon)[1])

    def test_published_fjsp_optima(self):
        optima = [66, 107, 221, 355, 119, 320, 397, 253, 210, 516]
        for i, value in enumerate(optima, 1):
            inst = load_fjsp(f"../data/fattahi/SFJS{i}.fjs")
            _, found, schedule, _ = solve(build("FJSP", inst))
            errors, objective = check("FJSP", inst, schedule)
            self.assertEqual((found, objective, bool(errors)), (value, value, False))

    def test_example_of_the_paper(self):
        """Job 1: A for 1, then B for 2. Job 2: B for 2, then A for 4."""
        inst = dict(n=2, m=2, jobs=[[(0, 1), (1, 2)], [(1, 2), (0, 4)]])
        ref, faulty = build("JSP", inst), build("JSP", inst, "U_noov_last_machine")
        self.assertEqual((solve(ref)[1], solve(faulty)[1]), (6, 6))
        w = {k: int(k in ((0, 1), (1, 0))) for k in ref.iface}
        self.assertEqual((solve(ref, w, 8)[1], solve(faulty, w, 8)[1]), (2, 1))


class TestStoredResults(unittest.TestCase):
    def test_recomputed_verdicts_equal_the_stored_ones(self):
        """All faults on the first small instance of each family: value test, checker and ten probes."""
        for f in FAMILIES:
            inst = gen(f, *SIZES[f][0], 0)
            n, m = SIZES[f][0]
            ref = build(f, inst)
            _, value, schedule, _ = solve(ref)
            horizon = math.ceil(1.25 * schedule_end(f, inst, schedule))
            rng = random.Random(f"{f}{n}{m}0mixed1.25")
            weights = [direction(f, ref, rng) for _ in range(10)]
            target = [solve(ref, w, horizon)[1] for w in weights]
            records = list(stored(f, 0, 0))
            self.assertEqual(len(records), sum(map(len, FAULTS[f].values())))
            for r in records:
                with self.subTest(family=f, fault=r["fault"]):
                    model = build(f, inst, r["fault"])
                    self.assertEqual(solve(model)[1] != value, r["val_flag"])
                    probes = [p[3] for p in r["probe"] if p[:2] == ["mixed", 1.25]]
                    again = [solve(model, w, horizon)[1] != t for w, t in zip(weights, target)]
                    self.assertEqual(again, probes)


if __name__ == "__main__":
    unittest.main()
