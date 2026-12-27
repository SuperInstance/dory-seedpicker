#!/usr/bin/env python3
"""The seeded-logic world — copied verbatim in behaviour from the original
micro-experiment (papers-programme, paper 10, experiments/exp_seedpicker.py,
2026-12-27) so every score here is directly comparable with the original
results.json:

  geometry world continuity r = 0.706, scrambled control r = 0.024
  season-mean best scores (geometry): random ~-1.15, grid ~-1.10,
  kernel-learned -1.10 -> -0.83 over 6 seasons; no trend in control.

Seed = point in balanced-ternary lattice Z^6 (digits -1,0,1; 729 seeds).
Behaviour = smooth map (geometry world) or hash scramble (control world,
same seed set, geometry destroyed). Task = target behaviour vector.
Score = -||behaviour(seed) - target||.  Budget B = 12 evaluations/task.
"""
import hashlib
import math
import random

D = 6
LEVELS = (-1, 0, 1)
B = 12
SEASONS = 6
TASKS_PER_SEASON = 20
MASTER_SEED = 20261227
TASK_RNG_SEED = 777  # identical to the original harness

# Certified-success threshold, pre-stated 2026-12-27 before any LLM run:
# a task is a certified success if the picker's best score within its
# B evaluations is >= TAU. Chosen from the original results only:
# random's season means sit at ~-1.15 and the kernel picker's late-season
# means at ~-0.83, so -0.85 separates "learned-grade" from "chance-grade".
TAU = -0.85


def all_seeds():
    out = []

    def rec(i, cur):
        if i == D:
            out.append(tuple(cur))
            return
        for v in LEVELS:
            cur.append(v)
            rec(i + 1, cur)
            cur.pop()

    rec(0, [])
    return out


SEEDS = all_seeds()  # 729 lattice points

_rng = random.Random(MASTER_SEED)
M = [[_rng.uniform(-1, 1) for _ in range(D)] for _ in range(D)]


def behaviour_geo(coords):
    raw = [sum(M[i][j] * coords[j] for j in range(D)) for i in range(D)]
    return tuple(math.tanh(0.7 * x) for x in raw)


def behaviour_scrambled(coords):
    h = hashlib.sha256(repr(coords).encode()).digest()
    return tuple(((h[i] / 255.0) * 2 - 1) for i in range(D))


WORLDS = {"geometry": behaviour_geo, "scrambled": behaviour_scrambled}


def neighbours(coords):
    out = []
    for i in range(D):
        for dv in (-1, 1):
            c = list(coords)
            c[i] += dv
            if all(v in LEVELS for v in c):
                out.append(tuple(c))
    return out


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def score(beh, target):
    return -dist(beh, target)


def make_tasks(rng, n):
    return [tuple(rng.uniform(-0.9, 0.9) for _ in range(D)) for _ in range(n)]


def season_tasks():
    """Yield the exact task stream of the original harness: one RNG seeded
    777, tasks drawn season by season, 20 per season."""
    rng = random.Random(TASK_RNG_SEED)
    for _ in range(SEASONS):
        yield make_tasks(rng, TASKS_PER_SEASON)


def certified(best_score):
    return best_score >= TAU
