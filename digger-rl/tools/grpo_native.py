"""GRPO fine-tuning of a DOSBox pixel checkpoint (scratch_f8) on the native
game, from states in the hall-of-fame expert recordings.

train_grpo.py (Lessons 30-36) branches from states the policy itself
reached. Here each group starts where an expert was: P slots, each of G
native games replaying the same .drf recording in lockstep (the replay is
deterministic, so the G copies are in the same state; a snapshot is only
valid in its own library copy). Each iteration every slot

  1. advances its recording by a random --advance MIN,MAX ticks, keeping
     the last frames as the policy's history (frame offsets up to 24),
  2. snapshots each copy and hands it to the policy (play_stop),
  3. plays G sampled rollouts of up to --horizon steps (one tick each, as
     tools/native_yardstick.py), ending at death,
     R = 0.02 x points - died x (death + death_time x share of H not lived)
         + bootstrap x V(last state) if alive,
  4. restores the snapshots, so the recording carries on from there.

A rollout's advantage is (R - group mean) / group std on all its steps;
groups whose rollouts all score the same are dropped. Loss: PPO-clipped
on the logp recorded during the rollout, plus beta x k3 KL to the starting
policy. A slot whose recording ends, or passes --max-level, takes a new
recording (standard levels and rules only: play_flags() == 0).

    python tools/grpo_native.py checkpoints/digger_px128_scratch_f8.pt \\
        --run-name xg1 --iters 300
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from digger_env import stack_offsets  # noqa: E402
from digger_native import NativeGame  # noqa: E402
from tools.native_yardstick import frames, run as yard_run  # noqa: E402
from tools.policies import load_pixel_agent  # noqa: E402

DRF_GLOBS = ("vendor/digger/tests/data/*.drf",
             "vendor/digger/extras/good_games/*.drf", "data/drf/*.drf")


def recordings(holdout: str) -> list[tuple[str, bytes]]:
    seen, out = set(), []
    g = NativeGame()
    for pat in DRF_GLOBS:
        for f in sorted(glob.glob(str(ROOT / pat))):
            name = Path(f).name
            if name in seen or name == holdout:
                continue
            seen.add(name)
            b = open(f, "rb").read()
            try:
                g.play(b)
            except ValueError:
                continue
            if g.play_flags() == 0:
                out.append((name, b))
    return out


class Slot:
    """G copies replaying one recording in lockstep."""

    def __init__(self, G: int, recs, rng, span: int, size: int,
                 max_level: int):
        self.games = [NativeGame() for _ in range(G)]
        self.recs, self.rng, self.span, self.size = recs, rng, span, size
        self.max_level = max_level
        self.snaps = [None] * G
        self.hist = None
        self.new_recording()

    def new_recording(self) -> None:
        self.name, b = self.recs[self.rng.integers(len(self.recs))]
        for g in self.games:
            g.play(b)

    def _tick_all(self) -> dict:
        for g in self.games:
            g.tick(0)
        return self.games[0].info()

    def advance(self, n: int) -> None:
        """Replay n ticks (more if the expert is not alive at the end),
        keep the last `span` frames of copy 0 as the history."""
        keep: list[torch.Tensor] = []
        t = 0
        while True:
            inf = self._tick_all()
            t += 1
            if not inf["running"] or inf["level"] > self.max_level:
                self.new_recording()
                keep, t = [], 0
                n = int(self.rng.integers(self.span, 4 * self.span))
                continue
            if t > n - self.span:
                keep.append(frames(self.games[:1], self.size)[0])
                keep = keep[-self.span:]
            if t >= n and inf["alive"] and len(keep) == self.span:
                break
        s0 = [g.info()["score"] for g in self.games]
        assert len(set(s0)) == 1, f"copies out of sync: {s0}"
        self.hist = torch.stack(keep)                    # (span, 3, S, S)
        for i, g in enumerate(self.games):
            self.snaps[i] = g.save(self.snaps[i])

    def hand_over(self, seed: int) -> None:
        for i, g in enumerate(self.games):
            g.play_stop(seed + i)

    def restore(self) -> None:
        for g, s in zip(self.games, self.snaps):
            g.load(s)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("--run-name", required=True)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--slots", type=int, default=8, help="P, groups per iter")
    p.add_argument("--group", type=int, default=8, help="G")
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--advance", default="150,600")
    p.add_argument("--max-level", type=int, default=10)
    p.add_argument("--holdout", default="k1859075.drf")
    p.add_argument("--score-scale", type=float, default=0.02)
    p.add_argument("--death", type=float, default=10.0)
    p.add_argument("--death-time", type=float, default=15.0)
    p.add_argument("--bootstrap", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-games", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    agent, cfg = load_pixel_agent(a.policy, dev)
    ref = copy.deepcopy(agent).eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    ck0 = torch.load(a.policy, weights_only=False, map_location="cpu")
    offs = stack_offsets(cfg["frame_stack"], cfg.get("frame_offsets", ()))
    span, S = offs[0] + 1, cfg["obs_size"]
    recs = recordings(a.holdout)
    print(f"{len(recs)} recordings: {' '.join(n for n, _ in recs)}", flush=True)
    P, G, H = a.slots, a.group, a.horizon
    lo, hi = (int(x) for x in a.advance.split(","))
    slots = [Slot(G, recs, rng, span, S, a.max_level) for _ in range(P)]
    games = [g for s in slots for g in s.games]
    B = P * G
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    log = open(ROOT / "logs" / f"grpo_native_{a.run_name}.jsonl", "a")
    out_dir = ROOT / "data" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    oidx = torch.tensor([span - 1 - o for o in offs], device=dev)

    def stack(seq: torch.Tensor, t: torch.Tensor, b: torch.Tensor):
        """seq (B, span+H, 3, S, S); obs at step t of rollouts b."""
        fr = seq[b[:, None], t[:, None] + oidx[None]]   # (n, k, 3, S, S)
        return fr.flatten(1, 2).float().div_(255.0)

    def save(tag: str) -> Path:
        path = out_dir / f"grpo_native_{a.run_name}{tag}.pt"
        ck = dict(ck0)
        ck["agent"] = agent.state_dict()
        torch.save(ck, path)
        return path

    eval_games: list[NativeGame] = []

    def evaluate(it: int) -> None:
        agent.eval()
        if not eval_games:
            eval_games.extend(NativeGame() for _ in range(a.eval_games))
        eg = eval_games
        sc, lv, lives, _ = yard_run(agent, cfg, eg,
                                    [99 * 10000 + i for i in range(len(eg))],
                                    1.0, False, dev)
        rec = {"iter": it, "kind": "eval_sampled", "score": float(sc.mean()),
               "sem": float(sc.std() / np.sqrt(len(sc))),
               "level": float(lv.mean()),
               "life": float(np.mean([x for ls in lives for x in ls]))}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    seq = torch.zeros((B, span + H, 3, S, S), dtype=torch.uint8, device=dev)
    t0 = time.time()
    for it in range(1, a.iters + 1):
        tr = time.time()
        for j, s in enumerate(slots):
            s.advance(int(rng.integers(lo, hi + 1)))
            s.hand_over(int(rng.integers(1 << 31)))
            seq[j * G:(j + 1) * G, :span] = s.hist.to(dev)[None]
        levels = [s.games[0].info()["level"] for s in slots]
        acts = torch.zeros((B, H), dtype=torch.long, device=dev)
        logp0 = torch.zeros((B, H), device=dev)
        live = np.ones(B, bool)
        steps = np.zeros(B, int)
        died = np.zeros(B, bool)
        score0 = np.array([g.info()["score"] for g in games])
        allb = torch.arange(B, device=dev)
        agent.eval()
        for t in range(H):
            if not live.any():
                break
            with torch.no_grad():
                x = stack(seq, torch.full((B,), t, device=dev), allb)
                logits = agent.actor(agent.encode(x))
                dist = Categorical(logits=logits)
                act = dist.sample()
                acts[:, t] = act
                logp0[:, t] = dist.log_prob(act)
            an = act.cpu().numpy()
            for i in np.nonzero(live)[0]:
                g = games[i]
                g.tick(int(an[i]))
                steps[i] += 1
                if not g.info()["alive"]:
                    died[i], live[i] = True, False
            seq[:, span + t] = frames(games, S).to(dev)
        gain = np.array([g.info()["score"] for g in games]) - score0
        boot = np.zeros(B)
        if a.bootstrap:
            with torch.no_grad():
                x = stack(seq, torch.from_numpy(steps).to(dev), allb)
                boot = agent.critic(agent.encode(x)).squeeze(-1) \
                    .float().cpu().numpy()
        R = a.score_scale * gain + np.where(
            died, -(a.death + a.death_time * (1 - steps / H)),
            a.bootstrap * boot)
        for s in slots:
            s.restore()
        Rg = R.reshape(P, G)
        sd = Rg.std(1, keepdims=True)
        adv = ((Rg - Rg.mean(1, keepdims=True)) / (sd + 1e-6)).reshape(-1)
        keep = np.repeat(sd[:, 0] > 1e-3, G)
        t_roll = time.time() - tr

        # samples: (rollout, step) for steps taken in groups with signal
        bi, ti = np.nonzero((np.arange(H)[None] < steps[:, None]) &
                            keep[:, None])
        n = len(bi)
        stats = {}
        if n:
            bi_t = torch.from_numpy(bi).to(dev)
            ti_t = torch.from_numpy(ti).to(dev)
            adv_t = torch.from_numpy(adv.astype(np.float32)).to(dev)[bi_t]
            agent.train()
            cl, kl_l = [], []
            for _ in range(a.epochs):
                perm = torch.randperm(n, device=dev)
                for k in range(0, n, a.minibatch):
                    mb = perm[k:k + a.minibatch]
                    b, tt = bi_t[mb], ti_t[mb]
                    x = stack(seq, tt, b)
                    logits = agent.actor(agent.encode(x))
                    with torch.no_grad():
                        rlog = ref.actor(ref.encode(x)).log_softmax(-1)
                    lp_all = logits.log_softmax(-1)
                    ac = acts[b, tt]
                    lp = lp_all.gather(1, ac[:, None])[:, 0]
                    ratio = (lp - logp0[b, tt]).exp()
                    A = adv_t[mb]
                    pg = torch.max(-A * ratio, -A * ratio.clamp(
                        1 - a.clip, 1 + a.clip)).mean()
                    d = rlog.gather(1, ac[:, None])[:, 0] - lp
                    kl = (d.exp() - d - 1).mean()
                    loss = pg + a.beta * kl
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    opt.step()
                    cl.append(float(((ratio.detach() - 1).abs() > a.clip).float()
                                    .mean()))
                    kl_l.append(float(kl.detach()))
            stats = {"clip": round(np.mean(cl), 3),
                     "kl_ref": float(f"{np.mean(kl_l):.2e}")}
        rec = {"iter": it, "samples": int(n),
               "groups": int(keep.sum() // G), "R": round(float(R.mean()), 2),
               "gain": round(float(gain.mean()), 1),
               "died": round(float(died.mean()), 3),
               "steps": round(float(steps.mean()), 1),
               "levels": levels, "roll_s": round(t_roll, 1),
               "total_s": round(time.time() - t0), **stats}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if it % a.eval_every == 0 or it == a.iters:
            save(f"_it{it}")
            evaluate(it)
    save("")


if __name__ == "__main__":
    main()
