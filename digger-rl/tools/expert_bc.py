"""Behaviour cloning from expert recordings (.drf) on the native game.

The recordings (vendor/digger/tests/data, digger.org's hall of fame; see
tools/drf_replay.py) replay exactly on the native core. B replays run in
lockstep, each through whole files picked at random; at every tick the
digger is alive the student's input (train_native.py's, same as
tools/distill_native.py renders it) is labelled with the recorded input,
mapped to the 6 actions (any fire -> FIRE; fire with a direction is 0.5%
of expert ticks). States go through a FIFO buffer and are sampled at
random for cross-entropy updates. One file is held out: top-1 accuracy
on its states is reported.

The result is a train_native.py checkpoint (eval / --load). --init starts
from one (e.g. a student distilled from scratch_f8); its input settings
are then used.

    python tools/expert_bc.py --run-name bc_nat --arch nature --down 2 \
        --init data/checkpoints/native_distill_nature_d2.pt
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
from digger_native import NativeGame  # noqa: E402
from tools.distill_native import Stacks, student_frames  # noqa: E402

DATA = REPO / "vendor" / "digger" / "tests" / "data"
# NOOP, LEFT, RIGHT, UP, DOWN, FIRE (DiggerEnv's order)
DIR2A = {None: 0, "left": 1, "right": 2, "up": 3, "down": 4}


def label(last) -> int:
    d, fire = last
    return 5 if fire else DIR2A[d]


class Replays:
    """B recordings in lockstep; step() yields the (obs, action) pairs of
    the replays whose digger was alive before the tick."""

    def __init__(self, files, B, mode, down, offs, rng):
        self.files = [f.read_bytes() for f in files]
        self.rng = rng
        self.games = [NativeGame() for _ in range(B)]
        self.mode, self.down = mode, down
        for g in self.games:
            self._start(g)
        self.st = Stacks(offs)
        self.st.reset(student_frames(self.games, mode, down))
        self.ticks = 0

    def _start(self, g):
        g.play(self.files[self.rng.integers(len(self.files))])
        while not g.info()["alive"] and g.info()["running"]:
            g.tick(0)

    def step(self):
        x = self.st.get()
        alive = np.array([g.info()["alive"] for g in self.games], bool)
        acts = np.zeros(len(self.games), np.int64)
        refill = np.zeros(len(self.games), bool)
        for i, g in enumerate(self.games):
            g.tick(0)
            last = g.play_last()
            acts[i] = label(last) if last is not None else 0
            if not g.info()["running"]:
                self._start(g)
                refill[i] = True
            elif alive[i] and not g.info()["alive"]:
                while not g.info()["alive"] and g.info()["running"]:
                    g.tick(0)
                if not g.info()["running"]:
                    self._start(g)
                refill[i] = True
        self.ticks += len(self.games)
        self.st.push(student_frames(self.games, self.mode, self.down), refill)
        return x[alive], torch.from_numpy(acts[alive])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--init", default="", help="train_native checkpoint")
    p.add_argument("--arch", default="nature")
    p.add_argument("--width", type=int, default=1)
    p.add_argument("--obs", default="native", choices=["native", "px128"])
    p.add_argument("--down", type=int, default=2)
    p.add_argument("--offsets", default="0,1,2,3,6,10,16,24")
    p.add_argument("--holdout", default="k1859075.drf")
    p.add_argument("--extra", nargs="*", default=[],
                   help="more .drf files (e.g. digger.org's b1551225.drf)")
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--samples", type=int, default=20_000_000,
                   help="training samples drawn (minibatch x updates)")
    p.add_argument("--buffer", type=int, default=300_000)
    p.add_argument("--warmup", type=int, default=50_000)
    p.add_argument("--ratio", type=int, default=4,
                   help="minibatch samples drawn per new state")
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=500_000)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = tn.device()
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        c = ck["cfg"]
        a.arch, a.width, a.obs, a.down = c["arch"], c["width"], c["obs"], c["down"]
        a.offsets = c.get("offsets", "") or a.offsets
    offs = [int(o) for o in a.offsets.split(",")]

    files = sorted(DATA.glob("*.drf")) + [Path(f) for f in a.extra]
    files = [f for f in files if f.read_bytes()[:64].split(b"\n")[2].strip()[:1] == b"1"]
    train_f = [f for f in files if f.name != a.holdout]
    hold_f = [f for f in files if f.name == a.holdout]
    print(f"{len(train_f)} training recordings, held out: "
          f"{[f.name for f in hold_f]}", flush=True)

    src = Replays(train_f, a.games, a.obs, a.down, offs, rng)
    val = Replays(hold_f, 16, a.obs, a.down, offs, rng) if hold_f else None
    obs_shape = tuple(src.st.get().shape[1:])
    student = tn.Agent(obs_shape[0], obs_shape[1:], a.arch, a.width).to(dev)
    if a.init:
        student.load_state_dict(ck["model"])
    cfg = tn.Config(run_name=a.run_name, obs=a.obs, down=a.down,
                    offsets=a.offsets, arch=a.arch, width=a.width,
                    stack=len(offs), max_level=10)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr, eps=1e-5)
    print(f"bc -> {a.arch} x{a.width} on {a.obs} {obs_shape}, "
          f"{sum(x.numel() for x in student.parameters()) / 1e3:.0f}k params"
          + (f", init {a.init}" if a.init else ""), flush=True)

    cap = a.buffer
    buf_x = torch.zeros((cap, *obs_shape), dtype=torch.uint8)
    buf_a = torch.zeros(cap, dtype=torch.long)
    n_buf = head = 0
    drawn, credit = 0, 0.0
    next_log = a.log_every
    log = open(REPO / "logs" / f"bc_{a.run_name}.jsonl", "a")
    ckpt = tn.CKPT_DIR / f"native_bc_{a.run_name}.pt"
    t0 = time.time()
    run_loss = run_acc = 0.0
    n_upd = 0
    while drawn < a.samples:
        x, y = src.step()
        k = len(x)
        if k:
            idx = (head + torch.arange(k)) % cap
            buf_x[idx], buf_a[idx] = x, y
            head = (head + k) % cap
            n_buf = min(cap, n_buf + k)
            credit += k * a.ratio
        if n_buf < a.warmup:
            continue
        student.train()
        while credit >= a.minibatch:
            credit -= a.minibatch
            mb = torch.randint(0, n_buf, (a.minibatch,))
            logits, _ = student(buf_x[mb].to(dev))
            yb = buf_a[mb].to(dev)
            logp = F.log_softmax(logits, -1)
            loss = F.nll_loss(logp, yb)
            if a.ent_coef:
                loss = loss + a.ent_coef * (logp.exp() * logp).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            opt.step()
            drawn += a.minibatch
            n_upd += 1
            run_loss += loss.item()
            run_acc += (logits.argmax(-1) == yb).float().mean().item()
        if drawn >= next_log:
            next_log += a.log_every
            vacc = None
            if val:
                student.eval()
                hits = tot = 0
                with torch.no_grad():
                    for _ in range(64):
                        vx, vy = val.step()
                        if len(vx):
                            pr = student(vx.to(dev))[0].argmax(-1).cpu()
                            hits += int((pr == vy).sum()); tot += len(vy)
                vacc = round(hits / max(tot, 1), 4)
            rec = dict(drawn=drawn, states=src.ticks, loss=round(run_loss / n_upd, 4),
                       acc=round(run_acc / n_upd, 4), val_acc=vacc,
                       sps=round(drawn / (time.time() - t0)))
            run_loss = run_acc = 0.0
            n_upd = 0
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save({"model": student.state_dict(), "cfg": asdict(cfg),
                        "step": drawn, "obs_shape": obs_shape}, ckpt)
    torch.save({"model": student.state_dict(), "cfg": asdict(cfg),
                "step": drawn, "obs_shape": obs_shape}, ckpt)
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()
