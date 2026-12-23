"""PPO on the headless native Digger (digger_native.py), CleanRL-style.

The emulator is gone, so the environment costs ~60 us per step per core and
the network on MPS is the bottleneck. Everything here is sized for that:
many envs (128), short rollouts, palette-gray 160x100 input (the 320x200
game screen box-downsampled 2x), and small encoders.

    python train_native.py --run-name nat1 --total-steps 50_000_000
    python train_native.py eval data/checkpoints/native_nat1.pt --games 100

One step is one game tick (~15 Hz); reward is 0.02 x score (emerald 0.5);
an episode is one life (death onset ends it; the death sequence is skipped).

--heads hra splits the critic by reward source, as the Hybrid Reward
Architecture (van Seijen et al. 2017) does for Ms. Pac-Man: one value head
each for emerald (+ octave bonus), gold and monster (kills, bonus-mode eats,
the cherry) points, from the game's own scoring calls (native/scores_acc.c),
plus with --death-head D a head for -D at each death. Each head has its own
gamma (--head-gammas, death --death-gamma) and its own GAE; the policy's
advantage is their sum, as HRA's aggregator is a fixed sum.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Distribution

from digger_native import NativeVecEnv

# --heads hra: value heads by scoring source (digger_native.SOURCES columns)
HRA_HEADS = (("emerald", (0, 1)), ("gold", (2,)), ("monster", (3, 4, 5)))


def head_names(cfg) -> list[str]:
    names = [h for h, _ in HRA_HEADS] if cfg.heads == "hra" else ["score"]
    if cfg.heads == "hra" and cfg.death_head:
        names.append("death")
    return names


def head_gammas(cfg) -> np.ndarray:
    names = head_names(cfg)
    g = [float(x) for x in cfg.head_gammas.split(",") if x.strip()]
    if not g:
        g = [cfg.gamma]
    out = [g[i] if i < len(g) else g[-1] for i in range(len(names))]
    if names[-1] == "death":
        out[-1] = cfg.death_gamma
    return np.array(out, np.float32)

Distribution.set_default_validate_args(False)

REPO = Path(__file__).parent.resolve()
CKPT_DIR = REPO / "data" / "checkpoints"


# ------------------------------------------------------------------ model

class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


def encoder(arch: str, in_ch: int, hw: tuple[int, int], width: int = 1,
            fc: int = 256) -> nn.Sequential:
    """impala_s2: stride-2 4x4 stem, then three IMPALA stages (conv,
    maxpool/2, one res block) and a per-position FC on the last map.
    pool8: train_pixel's impala_pool8 (three stages of two res blocks, one
    more maxpool, FC) for small inputs. nature: DQN's NatureCNN."""
    h, w = hw
    layers: list[nn.Module] = []
    c = in_ch
    if arch == "nature":          # DQN's NatureCNN (8x8/4, 4x4/2, 3x3/1)
        for co, k, st in ((32 * width, 8, 4), (64 * width, 4, 2),
                          (64 * width, 3, 1)):
            layers += [nn.Conv2d(c, co, k, stride=st), nn.ReLU()]
            h, w, c = (h - k) // st + 1, (w - k) // st + 1, co
        lin = nn.Linear(c * h * w, fc)
        nn.init.orthogonal_(lin.weight, np.sqrt(2))
        nn.init.zeros_(lin.bias)
        return nn.Sequential(*layers, nn.Flatten(), lin, nn.ReLU())
    if arch == "impala_s2":
        layers += [nn.Conv2d(in_ch, 16 * width, 4, stride=2, padding=1),
                   nn.ReLU()]
        h, w, c = h // 2, w // 2, 16 * width
        blocks = 1
    elif arch == "pool8":
        blocks = 2
    else:
        raise ValueError(arch)
    for co in (16 * width, 32 * width, 32 * width):
        layers += [nn.Conv2d(c, co, 3, padding=1),
                   nn.MaxPool2d(3, stride=2, padding=1)]
        layers += [ResBlock(co) for _ in range(blocks)]
        h, w, c = (h + 1) // 2, (w + 1) // 2, co
    if arch == "pool8":
        layers.append(nn.MaxPool2d(3, stride=2, padding=1))
        h, w = (h + 1) // 2, (w + 1) // 2
    lin = nn.Linear(c * h * w, fc)
    nn.init.orthogonal_(lin.weight, np.sqrt(2))
    nn.init.zeros_(lin.bias)
    layers += [nn.ReLU(), nn.Flatten(), lin, nn.ReLU()]
    return nn.Sequential(*layers)


class Agent(nn.Module):
    """n_values > 1: one value per head, (N, n_values); head_hidden > 0
    gives each head its own hidden layer (HRA's per-head networks, here on
    a shared encoder)."""

    def __init__(self, in_ch: int, hw: tuple[int, int], arch: str,
                 width: int = 1, n_actions: int = 6, n_values: int = 1,
                 head_hidden: int = 0):
        super().__init__()
        self.encoder = encoder(arch, in_ch, hw, width)
        self.actor = nn.Linear(256, n_actions)
        self.n_values, self.head_hidden = n_values, head_hidden
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)
        if head_hidden:
            self.hid = nn.Conv1d(256 * n_values, head_hidden * n_values, 1,
                                 groups=n_values)
            self.critic = nn.Conv1d(head_hidden * n_values, n_values, 1,
                                    groups=n_values)
        else:
            self.critic = nn.Linear(256, n_values)
        nn.init.orthogonal_(self.critic.weight, 1.0)
        nn.init.zeros_(self.critic.bias)

    def forward(self, x_u8: torch.Tensor):
        z = self.encoder(x_u8.float() * (1.0 / 255.0))
        if self.head_hidden:
            h = F.relu(self.hid(z.repeat(1, self.n_values)[..., None]))
            v = self.critic(h)[..., 0]
        else:
            v = self.critic(z)
        return self.actor(z), (v.squeeze(-1) if self.n_values == 1 else v)


# ----------------------------------------------------------------- config

@dataclass
class Config:
    run_name: str = ""
    total_steps: int = 50_000_000
    num_envs: int = 256
    num_steps: int = 32
    threads: int = 10
    down: int = 2                 # 320x200 / down
    stack: int = 4
    offsets: str = ""             # e.g. "0,1,2,3,6,10,16,24" (overrides stack)
    skip: int = 1
    obs: str = "native"           # native: C-side gray stack at 320x200/down;
                                  # px128: DOSBox-style 128x128 RGB stack
    arch: str = "impala_s2"
    width: int = 1
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    epochs: int = 3
    minibatch: int = 2048
    clip: float = 0.1
    ent_coef: float = 0.01
    ent_coef_final: float = 0.003
    vf_coef: float = 0.5
    clip_vloss: bool = False      # train_pixel.py does not clip it
    max_grad_norm: float = 0.5
    amp: bool = True              # bf16 autocast in the update
    reward_scale: float = 0.02
    death_penalty: float = 0.0    # in reward units, at death onset
    heads: str = ""               # "hra": value heads by reward source
    head_gammas: str = ""         # per score head (last repeats); default gamma
    death_head: float = 0.0       # with hra: a death head, -this per death
    death_gamma: float = 0.995
    head_hidden: int = 0          # per-head hidden layer width (0: linear)
    max_level: int = 10
    start_prob: float = 0.0       # P(game starts at a random level 2..max_level)
    max_ep_ticks: int = 20000
    seed: int = 1
    load: str = ""
    save_every: int = 5_000_000
    eval_every: int = 10_000_000
    eval_games: int = 32


def parse() -> Config:
    p = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true",
                                                              "yes"),
                           default=v)
        else:
            p.add_argument(flag, type=type(v), default=v)
    return Config(**vars(p.parse_args()))


class ObsPipe:
    """Observation as the policy sees it. `native` with no `offsets` passes
    the C-side stack through. Otherwise frames come one at a time from the
    env (gray 320x200/down, or for `px128` 320x200 RGB area-resized to
    128x128 as train_pixel.py does) and are stacked here, on the device,
    at `offsets` (0 = newest; default the last `stack`), oldest first,
    refilled with the new frame where an episode ended."""

    def __init__(self, cfg: "Config", dev: torch.device):
        self.mode, self.dev = cfg.obs, dev
        offs = [int(o) for o in cfg.offsets.split(",") if o.strip()]
        self.offs = sorted(set(offs) if offs else range(cfg.stack),
                           reverse=True)
        self.span = self.offs[0] + 1
        self.passthrough = self.mode == "native" and not offs
        self.hist = None

    def env_kwargs(self, cfg: "Config") -> dict:
        if self.mode == "px128":
            return dict(stack=1, down=1, rgb=True)
        if self.passthrough:
            return dict(stack=cfg.stack, down=cfg.down, rgb=False)
        return dict(stack=1, down=cfg.down, rgb=False)

    def shape(self, env_shape) -> tuple:
        if self.mode == "px128":
            return (3 * len(self.offs), 128, 128)
        if self.passthrough:
            return tuple(env_shape)
        return (len(self.offs), *env_shape[-2:])

    def _frame(self, raw: np.ndarray) -> torch.Tensor:
        if self.mode != "px128":
            return torch.from_numpy(raw).to(self.dev)      # (N, 1, H, W)
        # area resize on the CPU: MPS lacks non-integer adaptive pooling
        t = F.interpolate(torch.from_numpy(raw).float(), size=(128, 128),
                          mode="area")
        return t.round().clamp(0, 255).to(torch.uint8).to(self.dev)

    def _stacked(self) -> torch.Tensor:
        return torch.cat([self.hist[:, self.span - 1 - o]
                          for o in self.offs], 1)

    def reset(self, raw: np.ndarray) -> torch.Tensor:
        if self.passthrough:
            return torch.from_numpy(raw).to(self.dev)
        f = self._frame(raw)
        self.hist = f[:, None].repeat(1, self.span, 1, 1, 1)
        return self._stacked()

    def step(self, raw: np.ndarray, done: np.ndarray) -> torch.Tensor:
        if self.passthrough:
            return torch.from_numpy(raw).to(self.dev)
        f = self._frame(raw)
        self.hist = torch.cat([self.hist[:, 1:], f[:, None]], 1)
        if done.any():
            d = torch.from_numpy(done).to(self.dev)
            self.hist[d] = f[d][:, None].repeat(1, self.span, 1, 1, 1)
        return self._stacked()


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ------------------------------------------------------------------- eval

@torch.no_grad()
def evaluate(agent: Agent, cfg: Config, games: int, greedy: bool,
             seed: int = 12345, start_level: int = 1) -> dict:
    """Full 3-life games from level 1, `games` in parallel; one game per
    env (an env's second game is not counted)."""
    dev = next(agent.parameters()).device
    pipe = ObsPipe(cfg, dev)
    env = NativeVecEnv(num_envs=games, threads=cfg.threads, skip=cfg.skip,
                       episodic_life=False, max_ep_ticks=60000, max_level=1,
                       start_prob=0.0, seed=seed, **pipe.env_kwargs(cfg))
    obs = pipe.reset(env.reset())
    done_games = np.zeros(games, bool)
    score = np.zeros(games)
    level = np.zeros(games)
    lives_ticks: list[int] = []
    l1_clean = np.zeros(games, bool)
    t = 0
    deaths = np.zeros(games, int)
    while not done_games.all():
        logits, _ = agent(obs)
        if greedy:
            a = logits.argmax(-1)
        else:
            a = Categorical(logits=logits).sample()
        raw, r, d, info = env.step(a.cpu().numpy())
        obs = pipe.step(raw, d | info["death"])   # refill each life, as in training
        t += 1
        live = ~done_games
        for i in np.nonzero(live & info["death"])[0]:
            lives_ticks.append(int(info["life_ticks"][i]))
            deaths[i] += 1
        l1_clean |= live & info["level_up"] & (info["level"] == 2) & \
            (deaths == 0)
        fin = live & d
        score[fin] = info["score"][fin]
        level[fin] = info["level"][fin]
        done_games |= d
    env.close()
    return {"score": float(score.mean()),
            "score_sem": float(score.std() / np.sqrt(games)),
            "level": float(level.mean()),
            "life": float(np.mean(lives_ticks)) if lives_ticks else 0.0,
            "l1_clean": int(l1_clean.sum()), "games": games}


# ------------------------------------------------------------------ train

def train(cfg: Config) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = device()
    name = cfg.run_name or time.strftime("nat_%m%d_%H%M")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = REPO / "logs" / f"native_{name}.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    logf = open(log_path, "a")

    pipe = ObsPipe(cfg, dev)
    env = NativeVecEnv(num_envs=cfg.num_envs, threads=cfg.threads,
                       skip=cfg.skip, episodic_life=True,
                       max_ep_ticks=cfg.max_ep_ticks,
                       max_level=cfg.max_level, start_prob=cfg.start_prob,
                       seed=cfg.seed, **pipe.env_kwargs(cfg))
    obs_shape = pipe.shape(env.obs_shape)
    in_ch, H, W = obs_shape
    names = head_names(cfg)
    K = len(names)
    gam = head_gammas(cfg)
    agent = Agent(in_ch, (H, W), cfg.arch, cfg.width, n_values=K,
                  head_hidden=cfg.head_hidden).to(dev)
    start_step = 0
    if cfg.load:
        ck = torch.load(cfg.load, map_location=dev)
        agent.load_state_dict(ck["model"])
        print(f"loaded {cfg.load} (step {ck.get('step', 0)})")
    nparams = sum(p.numel() for p in agent.parameters())
    print(f"run {name}: obs {obs_shape}, {cfg.arch} {nparams / 1e3:.0f}k "
          f"params, {cfg.num_envs} envs x {cfg.num_steps} steps, {dev}, "
          f"heads {dict(zip(names, gam.tolist()))}")
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)

    N, T = cfg.num_envs, cfg.num_steps
    obs_buf = torch.zeros((T, N, in_ch, H, W), dtype=torch.uint8, device=dev)
    act_buf = torch.zeros((T, N), dtype=torch.long, device=dev)
    logp_buf = torch.zeros((T, N), device=dev)
    val_buf = torch.zeros((T, N, K), device=dev)
    rew_buf = np.zeros((T, N, K), np.float32)
    done_buf = np.zeros((T, N), np.float32)

    obs = pipe.reset(env.reset())
    batch = N * T
    n_updates = cfg.total_steps // batch
    ep_ret = np.zeros(N)
    life_rets: deque = deque(maxlen=500)
    life_lens: deque = deque(maxlen=500)
    game_scores: deque = deque(maxlen=200)
    game_levels: deque = deque(maxlen=200)
    t_start = time.time()
    step = start_step
    next_save, next_eval = cfg.save_every, cfg.eval_every

    def save(tag: str):
        path = CKPT_DIR / f"native_{name}{tag}.pt"
        torch.save({"model": agent.state_dict(), "cfg": asdict(cfg),
                    "step": step, "obs_shape": obs_shape}, path)
        return path

    for upd in range(1, n_updates + 1):
        frac = (upd - 1) / n_updates
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1 - frac)
        ent_coef = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * frac
        t0 = time.time()
        agent.eval()
        with torch.no_grad():
            for t in range(T):
                logits, v = agent(obs)
                dist = Categorical(logits=logits)
                a = dist.sample()
                obs_buf[t] = obs
                act_buf[t] = a
                logp_buf[t] = dist.log_prob(a)
                val_buf[t] = v.view(N, K)
                o, r, d, info = env.step(a.cpu().numpy())
                if cfg.heads == "hra":
                    for k, (_, cols) in enumerate(HRA_HEADS):
                        rew_buf[t, :, k] = info["src"][:, list(cols)].sum(1) \
                            * cfg.reward_scale
                    if cfg.death_head:
                        rew_buf[t, :, -1] = -cfg.death_head * info["death"]
                else:
                    rr = r * cfg.reward_scale
                    if cfg.death_penalty:
                        rr = rr - cfg.death_penalty * info["death"]
                    rew_buf[t, :, 0] = rr
                done_buf[t] = d
                ep_ret += r
                for i in np.nonzero(d)[0]:
                    life_rets.append(ep_ret[i])
                    life_lens.append(info["life_ticks"][i])
                    ep_ret[i] = 0
                    if info["gameover"][i]:
                        game_scores.append(info["score"][i])
                        game_levels.append(info["level"][i])
                obs = pipe.step(o, d)
            next_v = agent(obs)[1].view(N, K).cpu().numpy()
        t_roll = time.time() - t0

        # GAE (done[t] = episode ended after step t)
        vals = val_buf.cpu().numpy()
        # per head, each with its own gamma; the policy uses their sum
        adv = np.zeros((T, N, K), np.float32)
        last = np.zeros((N, K), np.float32)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else vals[t + 1]
            nonterm = (1.0 - done_buf[t])[:, None]
            delta = rew_buf[t] + gam * nv * nonterm - vals[t]
            last = delta + gam * cfg.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + vals
        b_adv = torch.from_numpy(adv.sum(-1)).to(dev).flatten()
        b_ret = torch.from_numpy(ret).to(dev).flatten(0, 1)
        b_obs = obs_buf.flatten(0, 1)
        b_act = act_buf.flatten()
        b_logp = logp_buf.flatten()
        b_val = val_buf.flatten(0, 1)

        agent.train()
        t1 = time.time()
        clipfracs, kls = [], []
        for _ in range(cfg.epochs):
            perm = torch.randperm(batch, device=dev)
            for s in range(0, batch, cfg.minibatch):
                mb = perm[s:s + cfg.minibatch]
                with torch.autocast(dev.type, torch.bfloat16,
                                    enabled=cfg.amp):
                    logits, v = agent(b_obs[mb])
                logits, v = logits.float(), v.float().view(-1, K)
                dist = Categorical(logits=logits)
                logp = dist.log_prob(b_act[mb])
                ratio = (logp - b_logp[mb]).exp()
                a_mb = b_adv[mb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg = torch.max(-a_mb * ratio,
                               -a_mb * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
                               ).mean()
                if cfg.clip_vloss:
                    v_clip = b_val[mb] + (v - b_val[mb]).clamp(-cfg.clip,
                                                               cfg.clip)
                    vl = 0.5 * torch.max((v - b_ret[mb]) ** 2,
                                         (v_clip - b_ret[mb]) ** 2
                                         ).mean(0).sum()
                else:
                    vl_h = 0.5 * ((v - b_ret[mb]) ** 2).mean(0)
                    vl = vl_h.sum()
                ent = dist.entropy().mean()
                loss = pg + cfg.vf_coef * vl - ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    clipfracs.append(((ratio - 1).abs() > cfg.clip).float()
                                     .mean())
                    kls.append(((ratio - 1) - ratio.log()).mean())
        t_learn = time.time() - t1
        step += batch

        if upd % 10 == 0 or upd == n_updates:
            rec = {
                "step": step, "upd": upd,
                "sps": round(step / (time.time() - t_start)),
                "roll_s": round(t_roll, 2), "learn_s": round(t_learn, 2),
                "life_ret": round(float(np.mean(life_rets)), 1)
                if life_rets else None,
                "life_len": round(float(np.mean(life_lens)), 1)
                if life_lens else None,
                "game_score": round(float(np.mean(game_scores)), 1)
                if game_scores else None,
                "game_level": round(float(np.mean(game_levels)), 2)
                if game_levels else None,
                "ent": round(float(ent.detach()), 3),
                "vloss": round(float(vl.detach()), 4),
                "kl": float(f"{float(torch.stack(kls).mean()):.2e}"),
                "clip": round(float(torch.stack(clipfracs).mean()), 3),
            }
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
        if step >= next_save:
            save("")
            next_save += cfg.save_every
        if cfg.eval_every and step >= next_eval:
            ev = evaluate(agent, cfg, cfg.eval_games, greedy=False)
            ev.update(step=step, kind="eval_sampled")
            print(json.dumps(ev), flush=True)
            logf.write(json.dumps(ev) + "\n")
            logf.flush()
            save(f"_{step // 1_000_000}M")
            next_eval += cfg.eval_every
    save("")
    env.close()


def eval_main(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=12345)
    a = p.parse_args(argv)
    ck = torch.load(a.ckpt, map_location=device())
    cfg = Config(**{k: v for k, v in ck["cfg"].items()
                    if k in Config.__dataclass_fields__})
    in_ch, H, W = ck["obs_shape"]
    agent = Agent(in_ch, (H, W), cfg.arch, cfg.width,
                  n_values=len(head_names(cfg)),
                  head_hidden=cfg.head_hidden).to(device())
    agent.load_state_dict(ck["model"])
    agent.eval()
    for greedy in (False, True):
        r = evaluate(agent, cfg, a.games, greedy, seed=a.seed)
        r["mode"] = "greedy" if greedy else "sampled"
        print(json.dumps(r))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        eval_main(sys.argv[2:])
    else:
        train(parse())
