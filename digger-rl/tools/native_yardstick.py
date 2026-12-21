"""Yardstick: a DOSBox-trained pixel checkpoint (train_pixel.py) played on
the native game, with the input it was trained on.

The native game advances one game tick per call. Each agent step here
advances the game by --ratio ticks on average (an accumulator: with a
ratio under 1 some steps advance none and repeat the frame). One tick per
step (the default) reproduces scratch_f8's DOSBox evals; 0.855, the
ratio of 4 emulator frames to a tick as first estimated, costs it 20%. Frames are the
640x400 screen in DOSBox's colours (the 6-bit VGA DAC expanded as DOSBox
does: 128 -> 130, 64 -> 65), area-resized and truncated as
digger_env.preprocess_uint8 does, stacked at the checkpoint's frame
offsets and refilled after each death as tools/policies._Pixel does.
Full 3-life games from level 1, B games in lockstep.

    python tools/native_yardstick.py checkpoints/digger_px128_scratch_f8.pt --games 100
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from digger_env import stack_offsets  # noqa: E402
from digger_native import NativeGame  # noqa: E402
from tools.policies import load_pixel_agent  # noqa: E402

# native/vec.c PAL[palette][intensity], as the game's sdl_vid.c sets it
PAL = np.array([
    [[(0,0,0),(0,0,128),(0,128,0),(0,128,128),(128,0,0),(128,0,128),(128,64,0),
      (128,128,128),(64,64,64),(0,0,255),(0,255,0),(0,255,255),(255,0,0),
      (255,0,255),(255,255,0),(255,255,255)],
     [(0,0,0),(0,0,255),(0,255,0),(0,255,255),(255,0,0),(255,0,255),(255,128,0),
      (196,196,196),(128,128,128),(128,128,255),(128,255,128),(128,255,255),
      (255,128,128),(255,128,255),(255,255,128),(255,255,255)]],
    [[(0,0,0),(0,128,0),(128,0,0),(128,64,0),(0,0,128),(0,128,128),(128,0,128),
      (128,128,128),(64,64,64),(0,255,0),(255,0,0),(255,255,0),(0,0,255),
      (0,255,255),(255,0,255),(255,255,255)],
     [(0,0,0),(0,255,0),(255,0,0),(255,128,0),(0,0,255),(0,255,255),(255,0,255),
      (196,196,196),(128,128,128),(128,255,128),(255,128,128),(255,255,128),
      (128,128,255),(128,255,255),(255,128,255),(255,255,255)]]], np.int32)
_v = PAL >> 2
DOSPAL = torch.from_numpy(((_v << 2) | (_v >> 4)).astype(np.float32) / 255.0)


def frames(games, size: int) -> torch.Tensor:
    """(B, 3, size, size) uint8, digger_env.preprocess_uint8 on DOSBox colours."""
    idx = torch.stack([torch.from_numpy(g.screen() & 15).long() for g in games])
    pal = torch.stack([DOSPAL[g.info()["palette"] & 1][1 if g.info()["inten"] else 0]
                       for g in games])                       # (B, 16, 3)
    rgb = torch.gather(pal, 1, idx.view(len(games), -1, 1).expand(-1, -1, 3))
    rgb = rgb.view(len(games), 400, 640, 3).permute(0, 3, 1, 2)
    t = F.interpolate(rgb, size=(size, size), mode="area")
    return (t * 255.0).clamp(0, 255).to(torch.uint8)          # truncates


DEATHS: list = []   # (level, deathstage at onset, life steps, emeralds left, x, y)


def run(agent, cfg, games, seeds, ratio, argmax, dev, max_steps=40000,
        rng=True):
    B = len(games)
    offs = stack_offsets(cfg["frame_stack"], cfg.get("frame_offsets", ()))
    span = offs[0] + 1
    for g, s in zip(games, seeds):
        g.reset(1, s, rng)
    hist = frames(games, cfg["obs_size"])[:, None].repeat(1, span, 1, 1, 1)
    acc = np.zeros(B)
    alive_steps = np.zeros(B, int)
    lives = [[] for _ in range(B)]
    over = np.zeros(B, bool)
    l1_clean = np.zeros(B, bool)
    deaths = np.zeros(B, int)
    for _ in range(max_steps):
        if over.all():
            break
        x = torch.cat([hist[:, span - 1 - o] for o in offs], 1)
        with torch.no_grad():
            logits = agent.actor(agent.encode(x.to(dev).float().div_(255.0)))
        a = (logits.argmax(-1) if argmax else
             torch.distributions.Categorical(logits=logits).sample()).cpu().numpy()
        refill = np.zeros(B, bool)
        for i, g in enumerate(games):
            if over[i]:
                continue
            acc[i] += ratio
            n, acc[i] = int(acc[i]), acc[i] - int(acc[i])
            alive_steps[i] += 1
            for _ in range(n):
                prev = g.info()
                g.tick(int(a[i]))
                cur = g.info()
                if cur["level"] == 2 and prev["level"] == 1 and deaths[i] == 0:
                    l1_clean[i] = True
                if prev["alive"] and not cur["alive"]:
                    DEATHS.append((cur["level"], cur["deathstage"],
                                   alive_steps[i], cur["emeralds"],
                                   cur["x"], cur["y"]))
                    lives[i].append(alive_steps[i])
                    alive_steps[i] = 0
                    deaths[i] += 1
                    if cur["lives"] <= 1:
                        over[i] = True
                    else:
                        while not g.info()["alive"]:
                            g.tick(0)
                        refill[i] = True
                    break
        f = frames(games, cfg["obs_size"])
        hist = torch.cat([hist[:, 1:], f[:, None]], 1)
        if refill.any():
            r = torch.from_numpy(refill)
            hist[r] = f[r][:, None].repeat(1, span, 1, 1, 1)
    info = [g.info() for g in games]
    return (np.array([i["score"] for i in info]),
            np.array([i["level"] for i in info]), lives, l1_clean)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--ratio", type=float, default=1.0,
                   help="game ticks per agent step")
    p.add_argument("--argmax", action="store_true")
    p.add_argument("--no-rng", action="store_true",
                   help="the original game's RNG (randv = 0 at each life, as "
                        "on DOSBox) instead of a random seed per life")
    p.add_argument("--seed", type=int, default=99)
    a = p.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    agent, cfg = load_pixel_agent(a.ckpt, dev)
    games = [NativeGame() for _ in range(min(a.batch, a.games))]
    t = time.time()
    sc, lv, lf, cl = [], [], [], []
    for start in range(0, a.games, len(games)):
        n = min(len(games), a.games - start)
        s, l, lives, c = run(agent, cfg, games[:n],
                             [a.seed * 10000 + start + i for i in range(n)],
                             a.ratio, a.argmax, dev, rng=not a.no_rng)
        sc += list(s); lv += list(l); cl += list(c)
        lf += [x for ls in lives for x in ls]
    sc = np.array(sc)
    print(f"{a.ckpt} on native ({'greedy' if a.argmax else 'sampled'}, "
          f"ratio {a.ratio}{', no-rng' if a.no_rng else ''}): score {sc.mean():.0f} +- "
          f"{sc.std() / np.sqrt(len(sc)):.0f}, level {np.mean(lv):.2f}, "
          f"life {np.mean(lf):.0f} steps, L1 done {int((np.array(lv) > 1).sum())}"
          f"/{len(sc)}, L1 clean {sum(cl)}/{len(sc)}, "
          f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
