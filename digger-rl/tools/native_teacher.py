"""Fidelity check: the SmartHeuristic teacher on the native game.

Plays full 3-life games from level 1 with one teacher decision per game
tick and reports the numbers evaluate.py reports for DOSBox (score, life
length, level-1 clears), so the two games can be compared.

    python tools/native_teacher.py --games 20
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from digger_native import NativeGame  # noqa: E402
from tools.heuristic_agent import SmartHeuristic  # noqa: E402


def play(game: NativeGame, teacher, seed: int, max_ticks: int = 60000,
         noop_max: int = 0):
    game.reset(1, seed)
    for _ in range(np.random.default_rng(seed).integers(0, noop_max + 1)):
        game.tick(0)
    teacher.reset()
    lives, deaths, life_ticks, alive_t = [], 0, 0, 0
    l1_clean = l1_done = False
    prev = game.info()
    for _ in range(max_ticks):
        inf = game.info()
        if inf["alive"]:
            st = game.state()
            a = int(teacher(st))
            alive_t += 1
        else:
            a = 0
        game.tick(a)
        cur = game.info()
        if prev["alive"] and not cur["alive"]:
            lives.append(alive_t)
            alive_t = 0
            deaths += 1
            if cur["lives"] <= 1:
                break
        if cur["level"] == 2 and prev["level"] == 1:
            l1_done = True
            l1_clean = deaths == 0
        prev = cur
    return prev["score"], prev["level"], lives, l1_done, l1_clean


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noop-max", type=int, default=0,
                   help="random 0..N no-op ticks at the start of each game "
                        "(the opening is otherwise identical every game)")
    a = p.parse_args()
    game = NativeGame()
    t = time.time()
    scores, levels, lives, done, clean = [], [], [], 0, 0
    for g in range(a.games):
        s, lv, lf, d, c = play(game, SmartHeuristic(), a.seed + g,
                             noop_max=a.noop_max)
        scores.append(s); levels.append(lv); lives += lf
        done += d; clean += c
        print(f"game {g}: score {s} level {lv} lives {lf}", flush=True)
    sc = np.array(scores)
    print(f"teacher on native: score {sc.mean():.0f} +- "
          f"{sc.std() / np.sqrt(len(sc)):.0f}, life {np.mean(lives):.0f} "
          f"ticks, L1 cleared {done}/{a.games}, clean {clean}/{a.games}, "
          f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
