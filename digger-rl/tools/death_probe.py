"""Can the policy *see* its death coming? A death-prediction probe.

`collect`: the sampled pixel policy plays (fresh games, plus fresh level
starts with --start-prob); every step keeps the newest frame, the
policy's encoder features and its value. Each life's steps are labelled
with the number of steps until that life's death (lives cut off by
--max-steps are dropped).

`fit`: predicts "dies within k steps" (k = 16, 64, 256) on held-out
games (split by game) with

  linear   logistic regression on the frozen policy encoder features
  tuned    the policy encoder fine-tuned (+ new head), 8-frame stack
  fresh8   the same network from random init, 8-frame stack
  fresh1   the same network from random init, newest frame only

and reports ROC AUC. If linear ~ tuned, the policy's features already
hold the danger signal (the objective, not capacity, is the problem).
If fresh1 ~ fresh8, frame history adds little and an inner state is
unlikely to help; if every model is weak even at k = 16, the screen is
not enough.

    python -m tools.death_probe collect checkpoints/digger_px128_scratch_f8.pt \\
        --out data/probe/f8 --games 6 --workers 8
    python -m tools.death_probe fit checkpoints/digger_px128_scratch_f8.pt \\
        --data data/probe/f8
"""

from __future__ import annotations

import argparse
import collections
import glob
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from digger_env import DiggerEnv, preprocess_uint8, stack_offsets
from tools.policies import load_pixel_agent
from tools.symbolic_env import SymbolicDiggerEnv, env_step_skipped

KS = (16, 64, 256)


# ----------------------------------------------------------------- collect
def _collect(idx: int, a) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(a.seed * 1000 + idx)
    agent, cfg = load_pixel_agent(a.policy, torch.device("cpu"))
    offs = stack_offsets(cfg["frame_stack"], cfg.get("frame_offsets", ()))
    maxlen = offs[0] + 1
    env = SymbolicDiggerEnv(max_steps=10**9, clip_reward=False,
                            episodic_life=False,
                            start_states=a.start_states or None,
                            start_prob=a.start_prob)

    def frame():
        return preprocess_uint8(env._env._core.get_frame(), cfg["obs_size"],
                                cfg["color"])          # HWC uint8

    out = collections.defaultdict(list)
    for g in range(a.games):
        game = idx * 1000 + g
        env.reset()
        st = collections.deque([frame()] * maxlen, maxlen=maxlen)
        life, steps, done = [], 0, False
        while not done and steps < a.max_steps:
            x = torch.from_numpy(np.concatenate(
                [st[-1 - o].transpose(2, 0, 1) for o in offs], 0)
            ).float().div_(255)[None]
            with torch.no_grad():
                z = agent.encode(x)
                v = float(agent.critic(z)[0])
                act = int(torch.distributions.Categorical(
                    logits=agent.actor(z)[0]).sample())
            life.append((st[-1], z[0].numpy().astype(np.float16), v,
                         env._last_state.level, len(life) == 0))
            _, _, done, info = env_step_skipped(env, act, 4)
            steps += 1
            st.append(frame())
            if not (info.get("dying") or info.get("death_event") or done):
                continue
            n = len(life)
            for t, (f, z, v, lv, first) in enumerate(life):
                out["frames"].append(f)
                out["feats"].append(z)
                out["value"].append(v)
                out["level"].append(lv)
                out["ttd"].append(n - t)          # steps until the death
                out["first"].append(first)
                out["game"].append(game)
            life = []
            while not done and (env._last_state.dying
                                or env._last_state.digger is None):
                _, _, done, info = env_step_skipped(env, 0, 4)
            st = collections.deque([frame()] * maxlen, maxlen=maxlen)
        print(f"[w{idx}] game {g}: level {env._last_state.level} score "
              f"{env._env._last_score} steps {steps}", flush=True)
    if not out["ttd"]:
        return
    np.savez(f"{a.out}/w{idx}.npz",
             frames=np.stack(out["frames"]), feats=np.stack(out["feats"]),
             value=np.array(out["value"], np.float32),
             level=np.array(out["level"], np.int16),
             ttd=np.array(out["ttd"], np.int32),
             first=np.array(out["first"], bool),
             game=np.array(out["game"], np.int32))
    env.close()


def collect(a) -> None:
    Path(a.out).mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_collect, args=(i, a)) for i in range(a.workers)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()


# --------------------------------------------------------------------- fit
def auc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(bool)
    r = np.empty(len(s))
    r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit(a) -> None:
    files = sorted(glob.glob(f"{a.data}/w*.npz"))
    zs = [np.load(f) for f in files]
    D = {k: np.concatenate([z[k] for z in zs]) for k in zs[0].files}
    n = len(D["ttd"])
    Y = np.stack([D["ttd"] <= k for k in KS], 1).astype(np.float32)
    games = np.unique(D["game"])
    rng = np.random.default_rng(a.seed)
    test_g = rng.choice(games, max(1, len(games) // 5), replace=False)
    te = np.isin(D["game"], test_g)
    tr = ~te
    print(f"{n} steps, {len(games)} games ({te.sum()} test steps); "
          f"base rates " + " ".join(f"<={k}: {Y[:, i].mean():.3f}"
                                     for i, k in enumerate(KS)))
    res = {}
    # critic value as a baseline score (lower value ~ closer death?)
    res["-value"] = [auc(Y[te, i], -D["value"][te]) for i in range(len(KS))]

    dev = torch.device(a.device)
    # linear probe on frozen features
    X = torch.from_numpy(D["feats"].astype(np.float32))
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-4
    X = (X - mu) / sd
    lin = torch.nn.Linear(X.shape[1], len(KS)).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, Yt = X[tr].to(dev), torch.from_numpy(Y[tr]).to(dev)
    for _ in range(300):
        perm = torch.randperm(len(Xt), device=dev)
        for s in range(0, len(perm), 4096):
            j = perm[s:s + 4096]
            loss = F.binary_cross_entropy_with_logits(lin(Xt[j]), Yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = lin(X[te].to(dev)).cpu().numpy()
    res["linear"] = [auc(Y[te, i], p[:, i]) for i in range(len(KS))]
    print("linear", res["linear"], flush=True)
    if a.linear_out:
        # danger gate for tools.expert_iter play --danger
        pr = 1 / (1 + np.exp(-p))
        print("p(die<=k) quantiles 50/75/90%: " + " ".join(
            f"k={k}: " + "/".join(f"{x:.2f}" for x in
                                  np.quantile(pr[:, i], [.5, .75, .9]))
            for i, k in enumerate(KS)), flush=True)
        torch.save(dict(mu=mu, sd=sd, w=lin.weight.detach().cpu(),
                        b=lin.bias.detach().cpu(), ks=KS), a.linear_out)
        print(f"saved {a.linear_out}")
    if a.linear_only:
        return

    # CNNs on frame stacks
    _, cfg = load_pixel_agent(a.policy, torch.device("cpu"))
    offs8 = np.array(stack_offsets(cfg["frame_stack"],
                                   cfg.get("frame_offsets", ())))
    frames = torch.from_numpy(D["frames"])                  # N,H,W,C
    # a stack may not reach back past its life's first step: clamp
    t = np.arange(n)
    start = np.maximum.accumulate(np.where(D["first"], t, 0))
    from train_pixel import Agent

    def run(name, offs, init):
        offs_t = np.asarray(offs)
        net = Agent(num_actions=len(KS), in_channels=3 * len(offs_t),
                    width=cfg["encoder_width"],
                    in_hw=(cfg["obs_size"], cfg["obs_size"]),
                    arch=cfg.get("arch", "nature"))
        if init:
            sd_ = torch.load(a.policy, map_location="cpu",
                             weights_only=False)["agent"]
            net.encoder.load_state_dict({k[8:]: v for k, v in sd_.items()
                                         if k.startswith("encoder.")})
        net.to(dev).train()
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)

        def batch(j):
            idx = np.maximum(j[:, None] - offs_t[None], start[j][:, None])
            x = frames[torch.from_numpy(idx)]              # B,S,H,W,C
            x = x.permute(0, 1, 4, 2, 3).reshape(len(j), -1, *x.shape[2:4])
            return x.to(dev).float().div_(255)

        tri, tei = np.where(tr)[0], np.where(te)[0]
        Yd = torch.from_numpy(Y)
        best = None
        for ep in range(a.epochs):
            net.train()
            for s in range(0, len(tri), a.batch):
                j = tri[rng.integers(len(tri), size=a.batch)]
                loss = F.binary_cross_entropy_with_logits(
                    net.actor(net.encode(batch(j))), Yd[j].to(dev))
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            ps = []
            with torch.no_grad():
                for s in range(0, len(tei), 512):
                    j = tei[s:s + 512]
                    ps.append(net.actor(net.encode(batch(j))).cpu().numpy())
            p = np.concatenate(ps)
            r = [auc(Y[tei, i], p[:, i]) for i in range(len(KS))]
            print(f"{name} epoch {ep + 1}: " +
                  " ".join(f"{x:.3f}" for x in r), flush=True)
            best = r if best is None or r[1] > best[1] else best
        res[name] = best

    run("tuned", offs8, True)
    run("fresh8", offs8, False)
    run("fresh1", [0], False)
    print("\nROC AUC on held-out games (dies within k steps)")
    print(f"{'model':8s} " + " ".join(f"k={k:<5d}" for k in KS))
    for m, r in res.items():
        print(f"{m:8s} " + " ".join(f"{x:.3f}  " for x in r))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("policy")
    c.add_argument("--out", required=True)
    c.add_argument("--games", type=int, default=6, help="per worker")
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--start-states", default="data/save/levels_fresh")
    c.add_argument("--start-prob", type=float, default=0.3)
    c.add_argument("--max-steps", type=int, default=20000)
    c.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("fit")
    f.add_argument("policy")
    f.add_argument("--data", required=True)
    f.add_argument("--epochs", type=int, default=4)
    f.add_argument("--batch", type=int, default=128)
    f.add_argument("--lr", type=float, default=3e-4)
    f.add_argument("--device", default="mps")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--linear-out", help="save the linear probe here")
    f.add_argument("--linear-only", action="store_true")
    a = p.parse_args()
    collect(a) if a.cmd == "collect" else fit(a)


if __name__ == "__main__":
    main()
