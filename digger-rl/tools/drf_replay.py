"""Replay Digger Remastered recordings (.drf) on the native game and check
them against upstream's expected results (vendor/digger/tests/results).

    python tools/drf_replay.py                      # all of tests/data
    python tools/drf_replay.py path/to/game.drf ...
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from digger_native import NativeGame  # noqa: E402

DATA = REPO / "vendor" / "digger" / "tests" / "data"
RESULTS = REPO / "vendor" / "digger" / "tests" / "results"


def replay(game: NativeGame, drf: bytes, max_ticks: int = 5_000_000):
    """Run a recording to its end; returns (score, level, ticks)."""
    game.play(drf)
    for _ in range(max_ticks):
        if not game.info()["running"]:
            break
        game.tick(0)
    i = game.info()
    return i["score"], i["level"], i["ticks"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*")
    a = p.parse_args()
    files = [Path(f) for f in a.files] or sorted(DATA.glob("*.drf"))
    game = NativeGame()
    ok = 0
    for f in files:
        t = time.time()
        try:
            s, lv, tk = replay(game, f.read_bytes())
        except ValueError as e:
            print(f"{f.name:16s} skipped: {e}")
            continue
        exp = RESULTS / (f.name + ".out")
        want = dict(kv.split("=") for kv in exp.read_text().split()) \
            if exp.exists() else {}
        good = want and int(want["score"]) == s and int(want["level"]) == lv
        ok += bool(good)
        print(f"{f.name:16s} score {s:8d} level {lv:4d} ticks {tk:7d}"
              f"   expected {want.get('score', '?'):>8s} level "
              f"{want.get('level', '?'):>4s} frames {want.get('frames', '?'):>7s}"
              f"  {'OK' if good else 'MISMATCH'}  {time.time() - t:.1f}s",
              flush=True)
    print(f"{ok}/{len(files)} match")


if __name__ == "__main__":
    main()
