"""Vine branches for PPO: replay the policy's own pre-death states several times.

PPO plays every state once and judges actions against its critic. A
death decided by a route choice 64-256 steps earlier (the rewind probe,
HISTORY Lessons 33-36) is a weak, noisy signal that far back. A vine
worker (CPU process, own emulator) plays the current policy; at each
death it restores the snapshot from d ~ U[--vine-back] steps before it
and plays --vine-branches sampled continuations of up to --vine-horizon
steps. Each branch's return uses PPO's own reward and discount,

    R_i = sum_t g^t 0.02 x score_t  (+ g^H V(s_H) if alive at H)

with death terminal (episodic life) and g = --vine-gamma. With g = 1
(default) a branch is worth every point it scores to the horizon plus
the critic's value of the rest of the life if it is still alive: with
PPO's own 0.99 a death 200 steps on would cost only 0.99^200 = 13% of
that, which is why PPO alone does not avoid it. The first --vine-window steps of each
branch are sent back with A_i = (R_i - mean R) / (std R + 1): every
branch starts from the same state, so the group mean is an unbiased
baseline there. train_pixel.py adds a clipped policy-gradient term on
these steps, and regresses V(s_0) toward mean R.
"""

from __future__ import annotations

import collections
import multiprocessing as mp
import queue

import numpy as np
import torch

from digger_env import preprocess_uint8
from tools.symbolic_env import SymbolicDiggerEnv, env_step_skipped

KEEP = 8                    # snapshot every KEEP agent steps


def _worker(idx: int, agent_kwargs: dict, cfg: dict, wq, outq,
            seed: int) -> None:
    from train_pixel import Agent
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    agent = Agent(**agent_kwargs)
    agent.eval()
    offs = cfg["offs"]
    maxlen = offs[0] + 1
    gamma, scale = cfg["gamma"], cfg["reward_scale"]
    lo, hi = cfg["back"]
    env = SymbolicDiggerEnv(max_steps=10**9, clip_reward=False,
                            episodic_life=False,
                            start_states=cfg["start_states"],
                            start_prob=cfg["start_prob"])

    def frame():
        f = preprocess_uint8(env._env._core.get_frame(), cfg["obs_size"],
                             cfg["color"])
        return f.transpose(2, 0, 1) if f.ndim == 3 else f[None]

    def x_of(st):
        return torch.from_numpy(np.concatenate(
            [st[-1 - o] for o in offs], 0)).float().div_(255)[None]

    @torch.no_grad()
    def act(st):
        logits = agent.actor(agent.encode(x_of(st)))[0]
        d = torch.distributions.Categorical(logits=logits)
        a = d.sample()
        return int(a), float(d.log_prob(a))

    def sync(block: bool) -> bool:
        w = None
        try:
            w = wq.get(block=block)
            while True:
                w = wq.get_nowait()
        except queue.Empty:
            pass
        if w is None:
            return True
        if w == "stop":
            return False
        agent.load_state_dict(w)
        return True

    def branch(snap, stack0):
        env.restore_snapshot(snap)
        st = collections.deque(stack0, maxlen=maxlen)
        frames, acts, logps = [], [], []
        R, disc, alive = 0.0, 1.0, True
        score = env._env._last_score
        for t in range(cfg["horizon"]):
            if t:
                fr = frame()
                st.append(fr)
                if t < cfg["window"]:
                    frames.append(fr)
            a, lp = act(st)
            if t < cfg["window"]:
                acts.append(a)
                logps.append(lp)
            _, _, done, info = env_step_skipped(env, a, 4)
            new = env._env._last_score
            R += disc * scale * (new - score)
            score = new
            disc *= gamma
            if info.get("dying") or info.get("death_event") or done:
                alive = False
                break
        if alive:
            st.append(frame())
            with torch.no_grad():
                R += disc * float(agent.value(x_of(st))[0])
        return dict(frames=np.stack(frames) if frames else None,
                    acts=np.array(acts, np.int64),
                    logp=np.array(logps, np.float32), R=R, alive=alive,
                    steps=t + 1)

    if not sync(block=True):
        return
    env.reset()
    st = collections.deque([frame()] * maxlen, maxlen=maxlen)
    snaps: collections.deque = collections.deque(maxlen=hi // KEEP + 2)
    n = 0
    while True:
        s = env._last_state
        if n % KEEP == 0 and s.digger is not None and not s.dying:
            snaps.append((n, env.snapshot(), list(st)))
        a, _ = act(st)
        _, _, done, info = env_step_skipped(env, a, 4)
        n += 1
        st.append(frame())
        died = info.get("dying") or info.get("death_event") or done
        if not died:
            continue
        cand = [z for z in snaps if lo <= n - z[0] <= hi]
        if cand:
            n0, sn, sk = cand[rng.integers(len(cand))]
            cur = env.snapshot()
            br = [branch(sn, sk) for _ in range(cfg["branches"])]
            env.restore_snapshot(cur)
            outq.put(dict(stack0=np.stack(sk[-maxlen:]), branches=br,
                          back=n - n0, worker=idx))
            if not sync(block=False):
                return
        # play on through the death
        while not done and (env._last_state.dying
                            or env._last_state.digger is None):
            _, _, done, info = env_step_skipped(env, 0, 4)
        if done:
            env.reset()
        st = collections.deque([frame()] * maxlen, maxlen=maxlen)
        snaps.clear()
        n = 0


class VinePool:
    """Background vine workers; `drain()` returns the groups ready now."""

    def __init__(self, agent_kwargs: dict, cfg: dict, workers: int,
                 seed: int):
        ctx = mp.get_context("spawn")
        self.outq = ctx.Queue(maxsize=64)
        self.wqs = [ctx.Queue() for _ in range(workers)]
        self.procs = [ctx.Process(target=_worker, daemon=True, args=(
            i, agent_kwargs, cfg, self.wqs[i], self.outq, seed * 1000 + i))
            for i in range(workers)]
        for p in self.procs:
            p.start()

    def push(self, state_dict: dict) -> None:
        w = {k: v.detach().cpu() for k, v in state_dict.items()}
        for q in self.wqs:
            q.put(w)

    def drain(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self.outq.get_nowait())
            except queue.Empty:
                return out

    def close(self) -> None:
        for q in self.wqs:
            q.put("stop")
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def build_batch(groups: list[dict], offs: tuple[int, ...]):
    """Stacked obs (uint8), actions, logp_old, advantages of the window
    steps of every branch, plus each group's start stack and mean R."""
    maxlen = offs[0] + 1
    X, A, L, ADV, S0, R0 = [], [], [], [], [], []
    for g in groups:
        Rs = np.array([b["R"] for b in g["branches"]], np.float32)
        adv = (Rs - Rs.mean()) / (Rs.std() + 1.0)
        base = list(g["stack0"])
        S0.append(np.concatenate([base[-1 - o] for o in offs], 0))
        R0.append(Rs.mean())
        for b, ai in zip(g["branches"], adv):
            fr = base + (list(b["frames"]) if b["frames"] is not None else [])
            for t in range(len(b["acts"])):
                # frame list index of step t's newest frame
                k = maxlen - 1 + t
                X.append(np.concatenate([fr[k - o] for o in offs], 0))
                A.append(b["acts"][t])
                L.append(b["logp"][t])
                ADV.append(ai)
    return (np.stack(X), np.array(A, np.int64), np.array(L, np.float32),
            np.array(ADV, np.float32), np.stack(S0),
            np.array(R0, np.float32))
