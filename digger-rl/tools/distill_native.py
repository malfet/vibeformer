"""Distil scratch_f8 (or any train_pixel checkpoint) into a native-env
student of another architecture / input, DAgger-style, on the native game.

Can a given network mimic a policy known to play well? This separates
"the architecture cannot represent it" from "RL does not find it".

Each round, B games run in lockstep at one tick per step (the mapping
tools/native_yardstick.py validated). Every step both networks see the
same screen: the teacher its own DOSBox-style input (yardstick.frames),
the student train_native.py's input (palette gray box-downsampled by
--down, or px128). With probability beta a game's action comes from the
teacher, otherwise from the student (beta decays 1 -> 0 over --ramp
rounds), and every state is labelled with the teacher's action
distribution and value. The student fits KL(teacher || student) plus
--value-coef x MSE to the teacher's value on a FIFO buffer of the
latest --buffer states.

Reported per round: top-1 agreement and KL on the round's fresh states
(before training on them, so on states the current mixture visits), and
the scores of games played entirely by the student (beta = 0 from the
game's start), which come free once beta reaches 0.

The student is saved in train_native.py's checkpoint format, so
`train_native.py eval` scores it and `train_native.py --load` fine-tunes
it with PPO.

    python tools/distill_native.py --run-name d_s2 --arch impala_s2 --down 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import train_native as tn  # noqa: E402
from digger_env import stack_offsets  # noqa: E402
from digger_native import NativeGame  # noqa: E402
from tools.native_yardstick import PAL, frames as teacher_frames  # noqa: E402
from tools.policies import load_pixel_agent  # noqa: E402

_W = np.array([0.1846, 0.7231, 0.0923], np.float32)
# native/vec.c's palette gray: (uint16)(w . rgb + 0.5) in float32
GRAY = torch.from_numpy(np.floor((PAL.astype(np.float32) * _W).sum(-1)
                                 + np.float32(0.5)).astype(np.int32))
RGB = torch.from_numpy(PAL.astype(np.int32))


def student_frames(games, mode: str, down: int) -> torch.Tensor:
    """(B, C, H, W) uint8 as NativeVecEnv + train_native.ObsPipe give it."""
    idx = torch.stack([torch.from_numpy(g.screen()[::2, ::2] & 15).long()
                       for g in games])                       # (B, 200, 320)
    pi = [(g.info()["palette"] & 1, 1 if g.info()["inten"] else 0)
          for g in games]
    B = len(games)
    if mode == "px128":
        pal = torch.stack([RGB[p][i] for p, i in pi])         # (B, 16, 3)
        rgb = torch.gather(pal, 1, idx.view(B, -1, 1).expand(-1, -1, 3))
        rgb = rgb.view(B, 200, 320, 3).permute(0, 3, 1, 2).float()
        t = F.interpolate(rgb, size=(128, 128), mode="area")
        return t.round().clamp(0, 255).to(torch.uint8)
    pal = torch.stack([GRAY[p][i] for p, i in pi])            # (B, 16)
    g = torch.gather(pal, 1, idx.view(B, -1)).view(B, 200, 320)
    H, W = 200 // down, 320 // down
    g = g.view(B, H, down, W, down).sum((2, 4)) // (down * down)
    return g.to(torch.uint8)[:, None]


class Stacks:
    """Frame history per game, stacked at offsets (oldest first)."""

    def __init__(self, offs):
        self.offs = stack_offsets(0, offs)
        self.span = self.offs[0] + 1
        self.h = None

    def reset(self, f: torch.Tensor) -> None:
        self.h = f[:, None].repeat(1, self.span, 1, 1, 1)

    def push(self, f: torch.Tensor, refill: np.ndarray) -> None:
        self.h = torch.cat([self.h[:, 1:], f[:, None]], 1)
        if refill.any():
            r = torch.from_numpy(refill)
            self.h[r] = f[r][:, None].repeat(1, self.span, 1, 1, 1)

    def get(self) -> torch.Tensor:
        return torch.cat([self.h[:, self.span - 1 - o] for o in self.offs], 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="checkpoints/digger_px128_scratch_f8.pt")
    p.add_argument("--run-name", required=True)
    p.add_argument("--arch", default="impala_s2")
    p.add_argument("--width", type=int, default=1)
    p.add_argument("--obs", default="native", choices=["native", "px128"])
    p.add_argument("--down", type=int, default=4)
    p.add_argument("--offsets", default="0,1,2,3,6,10,16,24")
    p.add_argument("--games", type=int, default=64, help="games in lockstep")
    p.add_argument("--steps", type=int, default=256, help="steps per round")
    p.add_argument("--rounds", type=int, default=60)
    p.add_argument("--ramp", type=int, default=6,
                   help="beta = 1 - round / ramp, floored at 0")
    p.add_argument("--buffer", type=int, default=200_000)
    p.add_argument("--updates", type=int, default=200, help="per round")
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = tn.device()
    teacher, tcfg = load_pixel_agent(a.teacher, dev)
    t_offs = stack_offsets(tcfg["frame_stack"], tcfg.get("frame_offsets", ()))
    s_offs = [int(o) for o in a.offsets.split(",")]

    games = [NativeGame() for _ in range(a.games)]
    B = a.games
    seed_next = a.seed * 1_000_000
    for g in games:
        g.reset(1, seed_next); seed_next += 1
    ts, ss = Stacks(t_offs), Stacks(s_offs)
    ts.reset(teacher_frames(games, tcfg["obs_size"]))
    ss.reset(student_frames(games, a.obs, a.down))
    obs_shape = tuple(ss.get().shape[1:])

    cfg = tn.Config(run_name=a.run_name, obs=a.obs, down=a.down,
                    offsets=a.offsets, arch=a.arch, width=a.width,
                    stack=len(s_offs), max_level=10)
    student = tn.Agent(obs_shape[0], obs_shape[1:], a.arch, a.width).to(dev)
    nparams = sum(x.numel() for x in student.parameters())
    opt = torch.optim.Adam(student.parameters(), lr=a.lr, eps=1e-5)
    print(f"distil {a.teacher} -> {a.arch} x{a.width} on {a.obs} "
          f"{obs_shape}, {nparams / 1e3:.0f}k params", flush=True)

    cap = a.buffer
    buf_x = torch.zeros((cap, *obs_shape), dtype=torch.uint8)
    buf_p = torch.zeros((cap, 6))
    buf_v = torch.zeros(cap)
    n_buf, head = 0, 0

    pure = np.zeros(B, bool)       # game played by the student from its start
    alive_steps = np.zeros(B, int)
    finished: list[dict] = []
    log = open(REPO / "logs" / f"distill_{a.run_name}.jsonl", "a")
    ckpt = tn.CKPT_DIR / f"native_distill_{a.run_name}.pt"

    for rnd in range(a.rounds):
        beta = max(0.0, 1.0 - rnd / a.ramp) if a.ramp else 0.0
        t0 = time.time()
        xs, ps, vs, agree, kls = [], [], [], [], []
        student.eval()
        for _ in range(a.steps):
            xt, xs_ = ts.get().to(dev), ss.get()
            with torch.no_grad():
                zt = teacher.encode(xt.float().div_(255.0))
                lt = teacher.actor(zt)
                vt = teacher.critic(zt).squeeze(-1) if hasattr(teacher, "critic") \
                    else torch.zeros(B, device=dev)
                ls, _ = student(xs_.to(dev))
            pt = F.softmax(lt.float(), -1)
            lps = F.log_softmax(ls.float(), -1)
            agree.append((lt.argmax(-1) == ls.argmax(-1)).float().mean().item())
            kls.append((pt * (torch.log(pt + 1e-8) - lps)).sum(-1).mean().item())
            xs.append(xs_); ps.append(pt.cpu()); vs.append(vt.float().cpu())
            at = torch.distributions.Categorical(probs=pt).sample().cpu().numpy()
            ast = torch.distributions.Categorical(logits=ls).sample().cpu().numpy()
            use_t = rng.random(B) < beta
            act = np.where(use_t, at, ast)
            pure &= ~use_t
            refill = np.zeros(B, bool)
            for i, g in enumerate(games):
                prev = g.info()
                g.tick(int(act[i]))
                cur = g.info()
                alive_steps[i] += 1
                if prev["alive"] and not cur["alive"]:
                    refill[i] = True
                    if cur["lives"] <= 1:
                        if pure[i]:
                            finished.append(dict(score=cur["score"],
                                                 level=cur["level"]))
                        g.reset(1, seed_next); seed_next += 1
                        pure[i] = beta == 0.0
                    else:
                        while not g.info()["alive"]:
                            g.tick(0)
            ts.push(teacher_frames(games, tcfg["obs_size"]), refill)
            ss.push(student_frames(games, a.obs, a.down), refill)
        roll_s = time.time() - t0

        x = torch.cat(xs); pr = torch.cat(ps); v = torch.cat(vs)
        n = len(x)
        for j in range(0, n, cap):
            k = min(n - j, cap)
            idx = (head + torch.arange(k)) % cap
            buf_x[idx], buf_p[idx], buf_v[idx] = x[j:j + k], pr[j:j + k], v[j:j + k]
            head = (head + k) % cap
            n_buf = min(cap, n_buf + k)

        t1 = time.time()
        student.train()
        lossk = lossv = 0.0
        for _ in range(a.updates):
            mb = torch.randint(0, n_buf, (a.minibatch,))
            xb = buf_x[mb].to(dev)
            pb, vb = buf_p[mb].to(dev), buf_v[mb].to(dev)
            ls, vs_ = student(xb)
            kl = (pb * (torch.log(pb + 1e-8) - F.log_softmax(ls, -1))).sum(-1).mean()
            vl = F.mse_loss(vs_, vb)
            loss = kl + a.value_coef * vl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            opt.step()
            lossk += kl.item(); lossv += vl.item()
        learn_s = time.time() - t1

        recent = finished[-64:]
        rec = dict(round=rnd, beta=round(beta, 3), samples=(rnd + 1) * n,
                   agree=round(float(np.mean(agree)), 4),
                   kl=round(float(np.mean(kls)), 4),
                   train_kl=round(lossk / a.updates, 4),
                   train_vloss=round(lossv / a.updates, 4),
                   student_games=len(finished),
                   student_score=(round(float(np.mean([f["score"] for f in recent])), 1)
                                  if recent else None),
                   student_level=(round(float(np.mean([f["level"] for f in recent])), 2)
                                  if recent else None),
                   roll_s=round(roll_s, 1), learn_s=round(learn_s, 1))
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        torch.save({"model": student.state_dict(), "cfg": asdict(cfg),
                    "step": rec["samples"], "obs_shape": obs_shape,
                    "teacher": a.teacher}, ckpt)
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()
