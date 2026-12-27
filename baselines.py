#!/usr/bin/env python3
"""Non-LLM baselines, ported unchanged from the original harness
(exp_seedpicker.py) so the LLM arms are judged against the same pickers
that produced paper 10's first numbers."""
import math
import random

from world import B, SEEDS, dist, neighbours, score


def pick_random(rng, beh, target):
    best, bs = None, -1e9
    for s in rng.sample(SEEDS, B):
        sc = score(beh(s), target)
        if sc > bs:
            best, bs = s, sc
    return bs


def pick_grid(rng, beh, target):
    grid = [s for s in SEEDS if all(v in (-1, 1) for v in s)]  # 64 corners
    evals, best, bs = 0, None, -1e9
    cand = rng.sample(grid, B // 2)
    for s in cand:
        sc = score(beh(s), target)
        evals += 1
        if sc > bs:
            best, bs = s, sc
    pool = neighbours(best)
    rng.shuffle(pool)
    for s in pool[: B - evals]:
        sc = score(beh(s), target)
        if sc > bs:
            best, bs = s, sc
    return bs


class LearnedPicker:
    """Kernel regression over accumulated (task, seed, score) experience;
    experience persists across seasons (original implementation)."""

    def __init__(self):
        self.exp = []

    def _predict(self, task, seed):
        num = den = 0.0
        for (t, s, sc) in self.exp:
            w = math.exp(-dist(t, task) ** 2 / 0.5) * math.exp(
                -dist(s, seed) ** 2 / 2.0
            )
            num += w * sc
            den += w
        return num / den if den > 1e-12 else 0.0

    def pick(self, rng, beh, target):
        evals, best, bs = 0, None, -1e9

        def ev(s):
            nonlocal evals, best, bs
            sc = score(beh(s), target)
            evals += 1
            self.exp.append((target, s, sc))
            if sc > bs:
                best, bs = s, sc

        if len(self.exp) < 200:
            for s in rng.sample(SEEDS, B):
                ev(s)
            return bs
        ranked = sorted(SEEDS, key=lambda s: -self._predict(target, s))
        for s in ranked[: B // 2]:
            ev(s)
        pool = neighbours(best)
        rng.shuffle(pool)
        for s in pool[: B - evals]:
            ev(s)
        while evals < B:
            ev(rng.choice(SEEDS))
        return bs
