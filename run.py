#!/usr/bin/env python3
"""Run the Dory seed-picker experiment.

Arms (all at budget B=12 evaluations per task, same task stream as the
original harness — RNG seed 777, 20 tasks/season, up to 6 seasons):

  random / grid / kernel   non-LLM baselines, ported unchanged
  k1 k2 k3 k4              Dory2.0 picker at loop count k
  k1-long                  token-matched control: k=1 with 4x the
                           per-proposal output-token budget
  k1-distilled             k=1 + playbook distilled in-context from the
                           k4 arm's previous-season traces

Worlds: geometry (smooth map) and scrambled (hash control — geometry
destroyed; any season-over-season learning there is an artefact and
the geometry claim dies by K2).

Outcome per task: best score within budget; certified success if
best >= world.TAU. Primary metric: certified-success-per-budget
(successes / (tasks * B)) per arm per season, plus mean best score
(directly comparable with the original results.json).

Usage:
  python3 run.py --backend mock --seasons 1 --tasks 3            # smoke
  python3 run.py --backend hf --model ~/models/Dory2.0-4B-NVFP4 \
      --seasons 2 --tasks 6 --arms k1,k4,k1-distilled,random    # pilot
  python3 run.py --backend hf --model <dir>                     # full run

Writes results-<timestamp>.json and prints the kill-criteria verdicts
(K1..K5 from the README) evaluated on whatever was run — partial runs
report partial verdicts labelled as such.
"""
import argparse
import json
import random
import time

import baselines
from backends import make_backend
from llm_picker import LLMPicker, distil_playbook
from world import B, TASKS_PER_SEASON, WORLDS, certified, season_tasks


def run_arm_llm(backend, arm, beh, seasons_tasks, playbook_from=None):
    loops = {"k1": 1, "k2": 2, "k3": 3, "k4": 4,
             "k1-long": 1, "k1-distilled": 1}[arm]
    maxtok = 640 if arm == "k1-long" else 160
    picker = LLMPicker(backend, loops, max_new_tokens=maxtok)
    per_season = []
    for si, tasks in enumerate(seasons_tasks):
        if arm == "k1-distilled" and playbook_from is not None and si > 0:
            picker.playbook = distil_playbook(playbook_from.traces)
        scores = [picker.pick(beh, t, si + 1) for t in tasks]
        per_season.append({
            "season": si + 1,
            "mean_best": round(sum(scores) / len(scores), 3),
            "certified": sum(1 for s in scores if certified(s)),
            "tasks": len(scores),
            "cs_per_budget": round(
                sum(1 for s in scores if certified(s)) / (len(scores) * B), 4),
        })
    return per_season, picker


def run_arm_baseline(name, beh, seasons_tasks):
    rng = random.Random(777)
    learned = baselines.LearnedPicker()
    fns = {"random": lambda t: baselines.pick_random(rng, beh, t),
           "grid": lambda t: baselines.pick_grid(rng, beh, t),
           "kernel": lambda t: learned.pick(rng, beh, t)}
    per_season = []
    for si, tasks in enumerate(seasons_tasks):
        scores = [fns[name](t) for t in tasks]
        per_season.append({
            "season": si + 1,
            "mean_best": round(sum(scores) / len(scores), 3),
            "certified": sum(1 for s in scores if certified(s)),
            "tasks": len(scores),
            "cs_per_budget": round(
                sum(1 for s in scores if certified(s)) / (len(scores) * B), 4),
        })
    return per_season, None


def verdicts(results):
    """Evaluate the pre-stated kill criteria on the arms present.
    Returns strings; criteria whose arms/seasons are missing report
    NOT EVALUABLE rather than passing silently."""
    out = []
    geo = results.get("geometry", {})
    scr = results.get("scrambled", {})

    def cs(arm, world, season_idx=-1):
        try:
            return world[arm][season_idx]["cs_per_budget"]
        except Exception:
            return None

    def slope(arm, world):
        rows = world.get(arm)
        if not rows or len(rows) < 2:
            return None
        return (rows[-1]["cs_per_budget"] - rows[0]["cs_per_budget"]) / (
            len(rows) - 1)

    # K1: loop scaling by end of season 2
    k1s2, k4s2 = cs("k1", geo, 1), cs("k4", geo, 1)
    if k1s2 is None or k4s2 is None:
        out.append("K1 NOT EVALUABLE (needs k1 and k4, >=2 seasons)")
    else:
        out.append(f"K1 {'SURVIVES' if k4s2 >= 1.25 * max(k1s2, 1e-9) else 'FIRES — loop-scaling claim dead'}: "
                   f"k4 cs/budget S2={k4s2} vs k1={k1s2} (needs >=1.25x)")
    # K2: geometry learning must beat control learning
    sg, ss = slope("k4", geo), slope("k4", scr)
    if sg is None or ss is None:
        out.append("K2 NOT EVALUABLE (needs k4 in both worlds, >=2 seasons)")
    else:
        out.append(f"K2 {'SURVIVES' if sg > ss + 0.02 else 'FIRES — geometry-learning claim dead'}: "
                   f"geometry slope={sg:.4f}/season vs scrambled={ss:.4f}")
    # K3: some LLM arm >= 1.5x random after 2 seasons
    rnd = cs("random", geo, 1)
    llm = [cs(a, geo, 1) for a in ("k1", "k2", "k3", "k4")]
    llm = [x for x in llm if x is not None]
    if rnd is None or not llm:
        out.append("K3 NOT EVALUABLE (needs random + an LLM arm, >=2 seasons)")
    else:
        out.append(f"K3 {'SURVIVES' if max(llm) >= 1.5 * max(rnd, 1e-9) else 'FIRES — LLM-picker claim dead'}: "
                   f"best LLM cs/budget S2={max(llm)} vs random={rnd} (needs >=1.5x)")
    # K4: distillation closes >=30% of the k1->k4 gap by season 4
    d4, a4, b4 = cs("k1-distilled", geo, 3), cs("k1", geo, 3), cs("k4", geo, 3)
    if None in (d4, a4, b4):
        out.append("K4 NOT EVALUABLE (needs k1-distilled, k1, k4, >=4 seasons)")
    else:
        gap = b4 - a4
        closed = (d4 - a4) / gap if gap > 0 else 0.0
        out.append(f"K4 {'SURVIVES' if closed >= 0.30 else 'FIRES — in-context distillation claim dead'}: "
                   f"gap closed={closed:.0%}")
    # K5: k4 beats token-matched k1-long by >=10% by season 3
    e5, f5 = cs("k4", geo, 2), cs("k1-long", geo, 2)
    if e5 is None or f5 is None:
        out.append("K5 NOT EVALUABLE (needs k4 + k1-long, >=3 seasons)")
    else:
        out.append(f"K5 {'SURVIVES' if e5 >= 1.10 * max(f5, 1e-9) else 'FIRES — loops-beat-tokens claim dead'}: "
                   f"k4 S3={e5} vs k1-long={f5}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mock",
                    choices=["mock", "hf", "http", "llama"])
    ap.add_argument("--model", default="")
    ap.add_argument("--server-bin", default="",
                    help="llama-server binary (backend=llama)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--seasons", type=int, default=6)
    ap.add_argument("--tasks", type=int, default=TASKS_PER_SEASON)
    ap.add_argument("--worlds", default="geometry,scrambled")
    ap.add_argument("--arms", default="random,grid,kernel,k1,k2,k3,k4,"
                                      "k1-long,k1-distilled")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    arms = args.arms.split(",")
    all_tasks = [t[: args.tasks] for t in
                 list(season_tasks())[: args.seasons]]
    backend = None
    if any(a.startswith("k") for a in arms):
        backend = make_backend(
            args.backend,
            model_dir=args.model, base_url=args.base_url,
            model=args.model, server_bin=args.server_bin)
    results = {"meta": {"backend": args.backend, "model": args.model,
                        "seasons": args.seasons, "tasks": args.tasks,
                        "budget_B": B, "started": time.strftime("%FT%T%z")}}
    pickers = {}
    for wname in args.worlds.split(","):
        beh = WORLDS[wname]
        results[wname] = {}
        k4_picker = pickers.get((wname, "k4"))
        for arm in arms:
            t0 = time.time()
            if arm in ("random", "grid", "kernel"):
                rows, _ = run_arm_baseline(arm, beh, all_tasks)
            else:
                rows, pk = run_arm_llm(
                    backend, arm, beh, all_tasks,
                    playbook_from=k4_picker if arm == "k1-distilled"
                    else None)
                pickers[(wname, arm)] = pk
                if arm == "k4":
                    k4_picker = pk
                rows = rows
                results[wname][arm + "__tokens"] = pk.tokens
                results[wname][arm + "__wasted"] = pk.wasted
            results[wname][arm] = rows
            print(f"[{wname}] {arm}: "
                  + " ".join(f"S{r['season']}={r['cs_per_budget']}"
                             for r in rows)
                  + f"  ({time.time() - t0:.0f}s)", flush=True)
    results["verdicts"] = verdicts(results)
    for v in results["verdicts"]:
        print(v)
    out = args.out or f"results-{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
