"""Teacher-free expert iteration: search with the policy, distill the search.

`collect`: CPU workers play the sampled policy (fresh games, plus fresh
level starts with --start-prob). At chosen states s the emulator is
branched once per action a: play a for --commit steps, then the
policy for --horizon steps, --rollouts times with sampled actions
(--greedy --rollouts 1: one exact rollout, the emulator is
deterministic, but one rollout mistakes chance for cause). Q and the
death rate are averaged over the rollouts; each one is worth

    Q(s, a) = 0.02 x points  - death_cost   if it died
                             + V(s_H)        if it lived

with death_cost = 0.02 x --death-points (default 2300, the points of
an average life: a death costs a life, not ~100 steps of play as the
gamma-0.99 critic sees it). The search policy is

    pi_search(a | s) ~ pi(a | s) exp((Q(s, a) - max Q) / tau)

which keeps pi where all actions are alike and moves mass off the ones
that die. States are labelled 16/48/96 steps before each of the
policy's deaths (where the choice is made, Lesson 33) and at random
(1 in --rand-every snapshots), so the policy is also held in place
where nothing is at stake.

`distill`: minimises KL(pi_search || pi) on the labels (encoder +
actor; the critic is kept) and writes a new checkpoint.

    python -m tools.expert_iter collect POLICY --out data/exit/it1.npz --minutes 60
    python -m tools.expert_iter distill POLICY --data data/exit/it1.npz --out NEW.pt
"""

from __future__ import annotations

import argparse
import collections
import glob
import multiprocessing as mp
import queue
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from digger_env import DiggerEnv, preprocess_uint8, stack_offsets
from tools.policies import load_pixel_agent
from tools.symbolic_env import SymbolicDiggerEnv, env_step_skipped

KEEP = 8                    # snapshot every KEEP steps
BACKS = (16, 48, 96)        # label these many steps before a death
NA = DiggerEnv.NUM_ACTIONS


def _worker(idx: int, a, q, stop) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(a.seed * 1000 + idx)
    rng = np.random.default_rng(a.seed * 1000 + idx)
    agent, cfg = load_pixel_agent(a.policy, torch.device("cpu"))
    offs = stack_offsets(cfg["frame_stack"], cfg.get("frame_offsets", ()))
    maxlen = offs[0] + 1
    death_cost = 0.02 * a.death_points
    env = SymbolicDiggerEnv(max_steps=10**9, clip_reward=False,
                            episodic_life=False,
                            start_states=a.start_states or None,
                            start_prob=a.start_prob)

    def frame():
        f = preprocess_uint8(env._env._core.get_frame(), cfg["obs_size"],
                             cfg["color"])
        return f.transpose(2, 0, 1)                         # CHW

    def x_of(st):
        return np.concatenate([st[-1 - o] for o in offs], 0)

    @torch.no_grad()
    def policy(st):
        z = agent.encode(torch.from_numpy(x_of(st)).float().div_(255)[None])
        return F.log_softmax(agent.actor(z)[0], -1), z

    def dead(info):
        return bool(info.get("dying") or info.get("death_event"))

    def branch(snap, stack, act):
        env.restore_snapshot(snap)
        st = collections.deque(stack, maxlen=maxlen)
        score = env._env._last_score
        s0 = score
        for t in range(a.commit + a.horizon):
            if t < a.commit:
                x = act
            else:
                lp, _ = policy(st)
                x = int(lp.argmax()) if a.greedy else int(
                    torch.distributions.Categorical(logits=lp).sample())
            _, _, done, info = env_step_skipped(env, x, 4)
            st.append(frame())
            if dead(info) or done:
                return 0.02 * (env._env._last_score - s0) - death_cost, True
        with torch.no_grad():
            _, z = policy(st)
            v = float(agent.critic(z)[0])
        return 0.02 * (env._env._last_score - s0) + v, False

    def label(snap, stack, kind, back):
        lp, _ = policy(stack)
        Q, D = np.zeros(NA, np.float32), np.zeros(NA, np.float32)
        seeds = rng.integers(1 << 31, size=a.rollouts)
        for x in range(NA):
            for sd in seeds:
                # common random numbers: rollout k of every action draws
                # the same policy samples, so actions differ by the action
                torch.manual_seed(int(sd))
                qx, dx = branch(snap, stack, x)
                Q[x] += qx / a.rollouts
                D[x] += dx / a.rollouts
        logits = lp.numpy() + (Q - Q.max()) / a.tau
        tgt = np.exp(logits - logits.max())
        tgt /= tgt.sum()
        q.put(dict(x=x_of(stack), tgt=tgt.astype(np.float32),
                   pi=np.exp(lp.numpy()).astype(np.float32), Q=Q, died=D,
                   kind=kind, back=back, level=snaps_level[0]))

    if a.cmd == "play":
        _play(a, env, idx, q, frame, policy, branch, maxlen, offs)
        return
    snaps_level = [1]
    while not stop.is_set():
        env.reset()
        st = collections.deque([frame()] * maxlen, maxlen=maxlen)
        snaps: collections.deque = collections.deque(
            maxlen=max(BACKS) // KEEP + 2)
        n, done = 0, False
        while not done and not stop.is_set():
            s = env._last_state
            if n % KEEP == 0 and s.digger is not None and not s.dying:
                snaps.append((n, env.snapshot(), list(st)))
                if rng.integers(a.rand_every) == 0:
                    cur = env.snapshot()
                    snaps_level[0] = s.level
                    label(snaps[-1][1], snaps[-1][2], 0, 0)
                    env.restore_snapshot(cur)
            lp, _ = policy(st)
            act = int(torch.distributions.Categorical(logits=lp).sample())
            _, _, done, info = env_step_skipped(env, act, 4)
            n += 1
            st.append(frame())
            if not (dead(info) or done):
                continue
            cur = env.snapshot()
            snaps_level[0] = env._last_state.level
            for b in BACKS:
                cand = [z for z in snaps if n - z[0] >= b]
                if cand:
                    n0, sn, sk = cand[-1]
                    label(sn, sk, 1, n - n0)
            env.restore_snapshot(cur)
            while not done and (env._last_state.dying
                                or env._last_state.digger is None):
                _, _, done, info = env_step_skipped(env, 0, 4)
            st = collections.deque([frame()] * maxlen, maxlen=maxlen)
            snaps.clear()
            n = 0
    env.close()


def _play(a, env, idx, q, frame, policy, branch, maxlen, offs) -> None:
    """Full fresh games; every --every steps the search picks the
    action (mode of pi x exp(Q / tau)) and holds it --commit steps; the
    sampled policy plays the rest. --every 0 = the policy alone."""
    rng = np.random.default_rng(a.seed * 1000 + idx)
    probe = None
    if a.danger:
        # linear death probe on the policy features (tools.death_probe
        # fit --linear-out): search only where p(die within k) > thr
        d = torch.load(a.danger, map_location="cpu")
        ki = list(d["ks"]).index(a.danger_k)
        probe = (d["mu"], d["sd"], d["w"][ki], float(d["b"][ki]))

    qhead = torch.load(a.qhead, map_location="cpu",
                       weights_only=False) if a.qhead else None
    if qhead is not None:
        qnet = _qnet(qhead["dim"])
        qnet.load_state_dict(qhead["state"])
        qnet.eval()

    @torch.no_grad()
    def qhat(st):
        _, z = policy(st)
        return qnet((z - qhead["mu"]) / qhead["sd"])[0].numpy()

    last_q = (None, None)

    def risky(st):
        if probe is None:
            return True
        _, z = policy(st)
        mu, sd, w, b = probe
        p = torch.sigmoid(((z[0] - mu) / sd) @ w + b)
        return float(p) > a.danger_thr

    for g in range(a.games):
        env.reset()
        st = collections.deque([frame()] * maxlen, maxlen=maxlen)
        n, deaths, done, searches, overrides = 0, 0, False, 0, 0
        plan: list[int] = []
        searched_here = False
        rec = collections.defaultdict(list)
        while not done and n < a.max_steps:
            s = env._last_state
            if (a.every and not plan and n % a.every == 0
                    and s.digger is not None and not s.dying
                    and risky(st)):
                snap, stack = env.snapshot(), list(st)
                lp, _ = policy(st)
                if qhead is not None:
                    # the learned search: Q from the head, no emulator
                    Q, D = qhat(st), np.full(NA, np.nan, np.float32)
                else:
                    Q, D = np.zeros(NA, np.float32), np.zeros(NA, np.float32)
                    seeds = rng.integers(1 << 31, size=a.rollouts)
                    for x in range(NA):
                        for sd in seeds:
                            torch.manual_seed(int(sd))
                            qx, dx = branch(snap, stack, x)
                            Q[x] += qx / a.rollouts
                            D[x] += dx / a.rollouts
                    env.restore_snapshot(snap)
                last_q = (Q, D)
                best = int(np.argmax(lp.numpy() + (Q - Q.max()) / a.tau))
                searches += 1
                overrides += best != int(lp.argmax())
                plan = [best] * a.commit
                searched_here = True
                torch.manual_seed(int(rng.integers(1 << 31)))
            from_plan = len(plan) == a.commit and searched_here
            searched_here = False
            if plan:
                act = plan.pop(0)
                if a.record:
                    lp, _ = policy(st)
            else:
                lp, _ = policy(st)
                act = int(torch.distributions.Categorical(logits=lp).sample())
            # record the search player's states (DAgger): each searched
            # state with the action it chose, plus 1 in --anchor-every
            # other steps (action -1) to hold the policy in place there
            if a.record and (from_plan or rng.integers(a.anchor_every) == 0):
                rec["x"].append(np.concatenate([st[-1 - o] for o in offs], 0))
                rec["pi"].append(np.exp(lp.numpy()).astype(np.float32))
                rec["act"].append(act if from_plan else -1)
                rec["override"].append(from_plan
                                       and act != int(lp.argmax()))
                nan = np.full(NA, np.nan, np.float32)
                rec["Q"].append(last_q[0] if from_plan else nan)
                rec["died"].append(last_q[1] if from_plan else nan)
            _, _, done, info = env_step_skipped(env, act, 4)
            n += 1
            st.append(frame())
            if info.get("dying") or info.get("death_event") or done:
                deaths += 1
                plan = []
                while not done and (env._last_state.dying
                                    or env._last_state.digger is None):
                    _, _, done, info = env_step_skipped(env, 0, 4)
                st = collections.deque([frame()] * maxlen, maxlen=maxlen)
        r = dict(worker=idx, game=g, score=env._env._last_score,
                 level=env._last_state.level, steps=n, deaths=deaths,
                 searches=searches, overrides=overrides)
        print(f"[w{idx}] {r}", flush=True)
        q.put(r)
        if a.record and rec["x"]:
            Path(a.record).mkdir(parents=True, exist_ok=True)
            np.savez(f"{a.record}/w{idx}_g{g}_s{a.seed}.npz",
                     x=np.stack(rec["x"]), pi=np.stack(rec["pi"]),
                     act=np.array(rec["act"], np.int8),
                     override=np.array(rec["override"], bool),
                     Q=np.stack(rec["Q"]), died=np.stack(rec["died"]))
    q.put("done")
    env.close()


def play(a) -> None:
    ctx = mp.get_context("spawn")
    q, stop = ctx.Queue(), ctx.Event()
    ps = [ctx.Process(target=_worker, args=(i, a, q, stop), daemon=True)
          for i in range(a.workers)]
    for p in ps:
        p.start()
    res, live = [], a.workers
    while live:
        r = q.get()
        if r == "done":
            live -= 1
        else:
            res.append(r)
    for p in ps:
        p.join(timeout=10)
    sc = np.array([r["score"] for r in res], float)
    life = np.array([r["steps"] / max(r["deaths"], 1) for r in res])
    lv = np.array([r["level"] for r in res])
    se = lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    print(f"{'search' if a.every else 'policy'} x {len(res)} games: score "
          f"{sc.mean():.0f} +- {se(sc):.0f}  life {life.mean():.0f} +- "
          f"{se(life):.0f}  level {lv.mean():.1f}  overrides "
          f"{sum(r['overrides'] for r in res)}/"
          f"{sum(r['searches'] for r in res)}", flush=True)


def collect(a) -> None:
    ctx = mp.get_context("spawn")
    q, stop = ctx.Queue(maxsize=256), ctx.Event()
    ps = [ctx.Process(target=_worker, args=(i, a, q, stop), daemon=True)
          for i in range(a.workers)]
    for p in ps:
        p.start()
    out, t0, last = [], time.time(), time.time()
    while time.time() - t0 < a.minutes * 60:
        try:
            out.append(q.get(timeout=5))
        except queue.Empty:
            pass
        if time.time() - last > 300:
            last = time.time()
            _report(out, time.time() - t0)
    stop.set()
    time.sleep(2)
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            break
    for p in ps:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate()
    _report(out, time.time() - t0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **{k: np.stack([o[k] for o in out]) if
                       isinstance(out[0][k], np.ndarray) else
                       np.array([o[k] for o in out]) for k in out[0]})
    print(f"wrote {a.out}: {len(out)} labels", flush=True)


def _report(out, sec) -> None:
    if not out:
        print(f"{sec / 60:.0f} min: no labels yet", flush=True)
        return
    kind = np.array([o["kind"] for o in out])
    died = np.stack([o["died"] for o in out])
    pi = np.stack([o["pi"] for o in out])
    tgt = np.stack([o["tgt"] for o in out])
    p_die = (pi * died).sum(1)              # policy mass on fatal actions
    t_die = (tgt * died).sum(1)
    kl = (tgt * (np.log(tgt + 1e-9) - np.log(pi + 1e-9))).sum(1)
    for k, name in ((1, "pre-death"), (0, "random")):
        m = kind == k
        if m.any():
            print(f"{sec / 60:.0f} min {name:9s} n {m.sum():5d}  "
                  f"death rate {died[m].mean():.2f}  all die "
                  f"{(died[m] == 1).all(1).mean():.2f}  spread "
                  f"{(died[m].max(1) - died[m].min(1)).mean():.2f}  pi death "
                  f"{p_die[m].mean():.3f} -> search {t_die[m].mean():.3f}  "
                  f"KL {kl[m].mean():.3f}", flush=True)


def distill(a) -> None:
    if a.hard:
        return distill_hard(a)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    agent, cfg = load_pixel_agent(a.policy, dev)
    zs = [np.load(f) for f in a.data]
    X = torch.from_numpy(np.concatenate([z["x"] for z in zs]))
    T = torch.from_numpy(np.concatenate([z["tgt"] for z in zs]))
    n = len(X)
    params = [p for k, p in agent.named_parameters()
              if not k.startswith(("critic", "surv"))]
    opt = torch.optim.Adam(params, lr=a.lr)
    agent.train()
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        tot, cnt = 0.0, 0
        for s in range(0, n, a.batch):
            j = perm[s:s + a.batch]
            lp = F.log_softmax(agent.actor(agent.encode(
                X[j].to(dev).float().div_(255))), -1)
            t = T[j].to(dev)
            loss = (t * (torch.log(t + 1e-9) - lp)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            tot += float(loss) * len(j)
            cnt += len(j)
        print(f"epoch {ep + 1}: KL(search || pi) {tot / cnt:.4f}", flush=True)
    ck = torch.load(a.policy, map_location="cpu", weights_only=False)
    ck["agent"] = {k: v.cpu() for k, v in agent.state_dict().items()}
    ck["config"] = dict(ck["config"], expert_iter=dict(
        policy=a.policy, data=a.data, epochs=a.epochs, lr=a.lr))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    print(f"wrote {a.out}", flush=True)


def distill_hard(a) -> None:
    """On `play --record` data: cross-entropy on the search player's
    action where it overrode the policy's argmax (all steps of the held
    plan), + --kl-coef x KL(pi_old || pi) on every recorded state, so
    the ~90% of states where search and policy agree stay put."""
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    agent, cfg = load_pixel_agent(a.policy, dev)
    files = [f for d in a.data for f in
             (sorted(glob.glob(f"{d}/*.npz")) if Path(d).is_dir() else [d])]
    zs = [np.load(f) for f in files]
    X = torch.from_numpy(np.concatenate([z["x"] for z in zs]))
    P = torch.from_numpy(np.concatenate([z["pi"] for z in zs]))
    A = torch.from_numpy(np.concatenate([z["act"] for z in zs])).long()
    O = torch.from_numpy(np.concatenate([z["override"] for z in zs]))
    W = O.float() + a.ce_agree * ((A >= 0) & ~O).float()
    n = len(X)
    print(f"{len(files)} files, {n} states: {int((A >= 0).sum())} searched,"
          f" {int(O.sum())} overrides", flush=True)
    params = [p for k, p in agent.named_parameters()
              if not k.startswith(("critic", "surv"))]
    opt = torch.optim.Adam(params, lr=a.lr)
    agent.train()
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        ce_t = kl_t = agree = cnt = wsum = 0.0
        for s in range(0, n, a.batch):
            j = perm[s:s + a.batch]
            lp = F.log_softmax(agent.actor(agent.encode(
                X[j].to(dev).float().div_(255))), -1)
            p0, w, act = P[j].to(dev), W[j].to(dev), A[j].clamp(min=0).to(dev)
            ce = -(lp.gather(1, act[:, None])[:, 0] * w).sum() / max(
                float(w.sum()), 1.0)
            kl = (p0 * (torch.log(p0 + 1e-9) - lp)).sum(-1).mean()
            loss = ce + a.kl_coef * kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            ce_t += float(ce.detach()) * float(w.sum())
            wsum += float(w.sum())
            kl_t += float(kl.detach()) * len(j)
            cnt += len(j)
            o = O[j].to(dev)
            agree += float((lp.argmax(-1) == act)[o].sum())
        print(f"epoch {ep + 1}: CE {ce_t / max(wsum, 1):.3f}  KL(old || pi) "
              f"{kl_t / cnt:.4f}  overrides now argmax "
              f"{agree / max(int(O.sum()), 1):.2f}", flush=True)
    ck = torch.load(a.policy, map_location="cpu", weights_only=False)
    ck["agent"] = {k: v.cpu() for k, v in agent.state_dict().items()}
    ck["config"] = dict(ck["config"], expert_iter=dict(
        policy=a.policy, data=a.data, epochs=a.epochs, lr=a.lr, hard=True,
        kl_coef=a.kl_coef, ce_agree=a.ce_agree))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    print(f"wrote {a.out}", flush=True)


def _qnet(dim: int) -> torch.nn.Module:
    return torch.nn.Sequential(torch.nn.Linear(dim, 256), torch.nn.ReLU(),
                               torch.nn.Linear(256, NA))


def fitq(a) -> None:
    """Can the network learn the search's action values? Fits an MLP on
    the frozen policy features to A = Q - mean_a Q of the searched
    states (`play --record`), held out by game file, and saves it for
    `play --qhead`. The state's level is irrelevant to the choice, so
    only the advantage is fitted."""
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    agent, cfg = load_pixel_agent(a.policy, dev)
    agent.eval()
    files = [f for d in a.data for f in
             (sorted(glob.glob(f"{d}/*.npz")) if Path(d).is_dir() else [d])]
    rng = np.random.default_rng(a.seed)
    test = set(rng.choice(len(files), max(1, len(files) // 5),
                          replace=False).tolist())
    Z, A, L, B, T = [], [], [], [], []
    for i, f in enumerate(files):
        z = np.load(f)
        if "Q" not in z.files:
            continue
        m = z["act"] >= 0
        x = torch.from_numpy(z["x"][m])
        with torch.no_grad():
            for s in range(0, len(x), 256):
                zz = agent.encode(x[s:s + 256].to(dev).float().div_(255))
                Z.append(zz.cpu())
        q = z["Q"][m]
        A.append(q - q.mean(1, keepdims=True))
        L.append(np.log(z["pi"][m] + 1e-9))
        B.append(z["act"][m])
        T.append(np.full(m.sum(), i in test))
    Z = torch.cat(Z)
    A, L, B, T = (np.concatenate(v) for v in (A, L, B, T))
    tr, te = ~T, T
    mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-4
    X = (Z - mu) / sd
    At = torch.from_numpy(A)
    net = _qnet(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=a.wd)
    tri = np.where(tr)[0]
    print(f"{len(files)} files, {len(A)} searched states "
          f"({te.sum()} held out); A std {A.std():.3f}", flush=True)

    def report(tag):
        net.eval()
        with torch.no_grad():
            p = net(X[te]).numpy()
        net.train()
        y = A[te]
        r2 = 1 - ((p - y) ** 2).mean() / y.var()
        corr = np.mean([np.corrcoef(p[i], y[i])[0, 1] for i in
                        range(len(y)) if y[i].std() > 1e-6])
        best = np.argmax(L[te] + (y - y.max(1, keepdims=True)) / a.tau, 1)
        pick = np.argmax(L[te] + (p - p.max(1, keepdims=True)) / a.tau, 1)
        pol = L[te].argmax(1)
        ov = best != pol
        print(f"{tag}: R2 {r2:.3f}  per-state corr {corr:.3f}  "
              f"picks search's action {np.mean(pick == best):.3f} "
              f"(policy argmax {np.mean(pol == best):.3f}); on overrides "
              f"{np.mean(pick[ov] == best[ov]):.3f} of {ov.sum()}", flush=True)

    report("epoch 0")
    for ep in range(a.epochs):
        perm = rng.permutation(tri)
        for s in range(0, len(perm), 256):
            j = perm[s:s + 256]
            loss = F.mse_loss(net(X[j]), At[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % max(1, a.epochs // 5) == 0:
            report(f"epoch {ep + 1}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, dim=X.shape[1],
                    policy=a.policy, data=a.data), a.out)
    print(f"wrote {a.out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("policy")
    c.add_argument("--out", required=True)
    c.add_argument("--minutes", type=float, default=60)
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--commit", type=int, default=4,
                   help="steps the branch action is held")
    c.add_argument("--horizon", type=int, default=64)
    c.add_argument("--rollouts", type=int, default=4,
                   help="rollouts per action (Q and death rate averaged)")
    c.add_argument("--greedy", action="store_true",
                   help="greedy instead of sampled rollouts (use with "
                        "--rollouts 1: the emulator is deterministic)")
    c.add_argument("--death-points", type=float, default=2300)
    c.add_argument("--tau", type=float, default=10.0)
    c.add_argument("--rand-every", type=int, default=6)
    c.add_argument("--start-states", default="data/save/levels_fresh")
    c.add_argument("--start-prob", type=float, default=0.3)
    c.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("distill")
    d.add_argument("policy")
    d.add_argument("--data", nargs="+", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--epochs", type=int, default=3)
    d.add_argument("--lr", type=float, default=3e-5)
    d.add_argument("--batch", type=int, default=128)
    d.add_argument("--device", default="mps")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--hard", action="store_true",
                   help="data from play --record: CE on overrides + KL anchor")
    d.add_argument("--kl-coef", type=float, default=1.0)
    d.add_argument("--ce-agree", type=float, default=0.0,
                   help="CE weight on searched states that agreed")
    g = sub.add_parser("play", help="play full games with the search "
                       "as the player (does the search beat the policy?)")
    g.add_argument("policy")
    g.add_argument("--games", type=int, default=1, help="per worker")
    g.add_argument("--workers", type=int, default=12)
    g.add_argument("--every", type=int, default=8,
                   help="search every N steps (0 = policy alone)")
    g.add_argument("--commit", type=int, default=4)
    g.add_argument("--horizon", type=int, default=64)
    g.add_argument("--rollouts", type=int, default=4)
    g.add_argument("--greedy", action="store_true")
    g.add_argument("--death-points", type=float, default=2300)
    g.add_argument("--tau", type=float, default=10.0)
    g.add_argument("--max-steps", type=int, default=6000)
    g.add_argument("--danger", help="linear death probe (.pt): search "
                   "only in states it flags")
    g.add_argument("--danger-k", type=int, default=64)
    g.add_argument("--danger-thr", type=float, default=0.4)
    g.add_argument("--record", help="dir: save the player's states")
    g.add_argument("--qhead", help="fitq head: use its Q instead of search")
    g.add_argument("--anchor-every", type=int, default=32)
    g.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("fitq", help="fit a Q head on recorded searches")
    f.add_argument("policy")
    f.add_argument("--data", nargs="+", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--epochs", type=int, default=50)
    f.add_argument("--wd", type=float, default=1e-3)
    f.add_argument("--tau", type=float, default=10.0)
    f.add_argument("--device", default="mps")
    f.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "play":
        a.start_states, a.start_prob, a.rand_every = "", 0.0, 1
    {"collect": collect, "distill": distill, "play": play,
     "fitq": fitq}[a.cmd](a)


if __name__ == "__main__":
    main()
