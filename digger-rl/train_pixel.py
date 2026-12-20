"""PPO training for Digger, CleanRL-style: single file, no gymnasium.

Pipeline:
  - DiggerEnv (raw 640x400 RGBA frames) -- one env per process due to the
    LibretroCore singleton constraint
  - Per policy step: hold action for frame_skip=4 emulator frames, sum reward
  - Preprocess: drop alpha, grayscale, area-resize to 84x84, float32 in [0,1]
  - Frame-stack last 4 preprocessed frames -> (4, 84, 84) policy input
  - NatureCNN encoder + linear actor head (Discrete 6) + linear critic head
  - Standard PPO: GAE, clipped policy ratio, clipped value loss, entropy bonus,
    advantage normalization, orthogonal init, linear LR anneal

Defaults aim at a sane first run on Apple Silicon MPS in ~10-30 min wall clock.
Tune via --total-timesteps and friends.
"""

from __future__ import annotations

import argparse
import collections
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Distribution

# Argument validation syncs with the device on every Categorical: ~15% of
# rollout time on MPS. The logits come from our own network.
Distribution.set_default_validate_args(False)
from torch.optim import Adam

from digger_env import DiggerEnv, DiggerVecEnv, stack_offsets
from tools.game_state import extract_state_ram
from tools.heuristic_agent import DodgeMonsters, GreedyEmerald, SmartHeuristic

REPO = Path(__file__).parent.resolve()
CKPT_DIR = REPO / "data" / "checkpoints"


def _bc_collect_teacher(vec: DiggerVecEnv, teacher, K: int,
                         in_ch: int, obs_size: int, tag: str = ""
                         ) -> tuple[np.ndarray, np.ndarray,
                                    np.ndarray, np.ndarray]:
    """Drive env with teacher action; record per step:

      - obs_store  : uint8 (K, in_ch, H, W) -- observation at step k
      - act_store  : int64 (K,)             -- teacher's chosen action
      - rew_store  : float32 (K,)           -- env reward emitted by that step
      - done_store : bool (K,)              -- env done flag after that step

    rew/done are needed when we want to fit the value head on MC returns
    during warmup (--bc-value); they're zero-cost otherwise.
    """
    obs_store = np.zeros((K, in_ch, obs_size, obs_size), dtype=np.uint8)
    act_store = np.zeros((K,), dtype=np.int64)
    rew_store = np.zeros((K,), dtype=np.float32)
    done_store = np.zeros((K,), dtype=bool)
    obs_np = vec.reset()
    teacher.reset()
    t0 = time.monotonic()
    for k in range(K):
        sym_state = extract_state_ram(vec._env._core.read_memory_region(0))
        t_action = int(teacher(sym_state))
        obs_store[k] = obs_np[0]
        act_store[k] = t_action
        obs_np, rewards, dones, _ = vec.step(np.array([t_action]))
        rew_store[k] = float(rewards[0])
        done_store[k] = bool(dones[0])
        if dones[0]:
            teacher.reset()
        if (k + 1) % 2000 == 0:
            sps = (k + 1) / (time.monotonic() - t0)
            print(f"{tag}  teacher-collect {k+1}/{K}  sps {sps:.0f}",
                  flush=True)
    print(f"{tag}  teacher-collected; action histogram: "
          + str(np.bincount(act_store, minlength=DiggerEnv.NUM_ACTIONS)
                .tolist()), flush=True)
    return obs_store, act_store, rew_store, done_store


def _mc_returns(rewards: np.ndarray, dones: np.ndarray,
                gamma: float) -> np.ndarray:
    """Discounted MC returns, resetting the bootstrap at each done flag.

    The last episode in the buffer is almost always unterminated; its
    running return starts at 0, which underestimates the true return
    for those tail states. That's acceptable: the value head only needs
    to start "in the right zip code" for PPO to refine; it doesn't have
    to be exact, and the standardise + rescale step downstream further
    decouples scale from the per-state target.
    """
    n = len(rewards)
    returns = np.zeros(n, dtype=np.float32)
    running = 0.0
    for t in range(n - 1, -1, -1):
        # dones[t] flags an episode that ended *on step t*; the value at
        # state t still includes reward t (last reward of the episode),
        # but the bootstrap for any t' < t shouldn't see beyond it.
        if t < n - 1 and dones[t]:
            running = 0.0
        running = float(rewards[t]) + gamma * running
        returns[t] = running
    return returns


def _bc_collect_student(agent: "Agent", vec: DiggerVecEnv, teacher,
                         K: int, device: torch.device, in_ch: int,
                         obs_size: int, tag: str = ""
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Student picks the action; teacher labels the same state. The
    student drives the trajectory, so (obs, teacher_label) pairs come
    from states the *student* actually visits. This is DAGGER's
    covariate-shift fix: pure BC labels states the teacher visited,
    which are exactly the states a competent student won't reach.
    """
    obs_store = np.zeros((K, in_ch, obs_size, obs_size), dtype=np.uint8)
    act_store = np.zeros((K,), dtype=np.int64)
    obs_np = vec.reset()
    teacher.reset()
    obs_t = torch.from_numpy(obs_np).to(device).float().mul_(1.0 / 255.0)
    t0 = time.monotonic()
    agree = 0
    for k in range(K):
        sym_state = extract_state_ram(vec._env._core.read_memory_region(0))
        t_action = int(teacher(sym_state))
        with torch.no_grad():
            s_action, _, _, _ = agent.act(obs_t)
        s_action_int = int(s_action.cpu().item())
        obs_store[k] = obs_np[0]
        act_store[k] = t_action
        if s_action_int == t_action:
            agree += 1
        obs_np, _, dones, _ = vec.step(np.array([s_action_int]))
        obs_t = torch.from_numpy(obs_np).to(device).float().mul_(1.0 / 255.0)
        if dones[0]:
            teacher.reset()
        if (k + 1) % 2000 == 0:
            sps = (k + 1) / (time.monotonic() - t0)
            print(f"{tag}  student-collect {k+1}/{K}  sps {sps:.0f}  "
                  f"agree {agree / (k+1):.1%}", flush=True)
    print(f"{tag}  student-collected; agree {agree / K:.1%}  "
          f"teacher action histogram: "
          + str(np.bincount(act_store, minlength=DiggerEnv.NUM_ACTIONS)
                .tolist()), flush=True)
    return obs_store, act_store


def _bc_train_epochs(agent: "Agent", optim: Adam,
                      obs_store: np.ndarray, act_store: np.ndarray,
                      epochs: int, batch_size: int,
                      max_grad_norm: float, device: torch.device,
                      seed: int, tag: str = "",
                      ret_store: np.ndarray | None = None,
                      vf_coef: float = 0.5
                      ) -> tuple[float, float] | None:
    """CE on (obs_store, act_store). Keeps uint8 dataset on CPU,
    transfers each minibatch to device as float32. Memory-safe for
    growing DAGGER datasets where preloading the full tensor as float
    on MPS would exceed unified-memory budget.

    When `ret_store` is provided, also fits the value head with MSE
    against the *standardised* returns (mean 0, std 1) and returns
    (ret_mean, ret_std) so the caller can rescale the critic's last
    linear back to raw-return units. Standardisation matters: raw
    returns are O(50) with reward-clipped Digger, which dwarfs CE
    (~1.0) and would have the optimiser ignore the actor entirely.
    """
    K = len(act_store)
    if K == 0:
        return None
    fit_value = ret_store is not None
    if fit_value:
        ret_mean = float(ret_store.mean())
        ret_std = float(ret_store.std()) + 1e-6
        norm_returns = (ret_store - ret_mean) / ret_std
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        perm = rng.permutation(K)
        ce_sum = 0.0
        v_sum = 0.0
        acc_sum = 0.0
        nb = 0
        for start in range(0, K, batch_size):
            mb = perm[start:start + batch_size]
            mb_obs = (torch.from_numpy(obs_store[mb]).to(device)
                      .float().mul_(1.0 / 255.0))
            mb_act = torch.from_numpy(act_store[mb]).to(device)
            z = agent.encode(mb_obs)
            logits = agent.actor(z)
            ce = F.cross_entropy(logits, mb_act)
            loss = ce
            v_val = 0.0
            if fit_value:
                # Critic encoder == actor encoder when separate_critic is
                # off; either way reuse the right z to avoid a double
                # forward through the conv stack.
                z_c = agent._critic_encode(mb_obs) if agent.separate_critic else z
                v = agent.critic(z_c).squeeze(-1)
                mb_ret = torch.from_numpy(norm_returns[mb]).to(device)
                v_loss = 0.5 * (v - mb_ret).pow(2).mean()
                loss = loss + vf_coef * v_loss
                v_val = v_loss.item()
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optim.step()
            ce_sum += ce.item()
            v_sum += v_val
            with torch.no_grad():
                acc_sum += (logits.argmax(-1) == mb_act).float().mean().item()
            nb += 1
        tail = f"  v_mse_norm {v_sum / nb:.3f}" if fit_value else ""
        print(f"{tag}  epoch {epoch + 1}/{epochs}  "
              f"ce {ce_sum / nb:.3f}  acc {acc_sum / nb:.3f}{tail}",
              flush=True)
    if fit_value:
        return ret_mean, ret_std
    return None


def _bc_eval(agent: "Agent", vec: DiggerVecEnv, num_episodes: int,
              device: torch.device, tag: str = "") -> list[int]:
    """Run N episodes with stochastic Categorical sampling (same path
    PPO would use during a rollout) and return the per-episode scores
    read from libretro RAM at full game-over.

    Counts only `real_done` (true game-over) so this is comparable to
    the teacher's reported scores. With episodic_life=True every life
    loss also raises done=True, but info["score"] is cumulative across
    lives, so counting all dones would average partial cumulative
    scores and deflate the reported mean (a 3-life game would log 3
    increasing scores). The vec wrapper auto-resets between lives;
    we keep stepping until real_done fires.
    """
    scores: list[int] = []
    obs_np = vec.reset()
    obs_t = torch.from_numpy(obs_np).to(device).float().mul_(1.0 / 255.0)
    while len(scores) < num_episodes:
        with torch.no_grad():
            action, _, _, _ = agent.act(obs_t)
        obs_np, _, dones, infos = vec.step(action.cpu().numpy())
        obs_t = torch.from_numpy(obs_np).to(device).float().mul_(1.0 / 255.0)
        ep_over = bool(infos[0].get("real_done", dones[0]))
        if ep_over:
            score = int(infos[0].get("score", 0))
            scores.append(score)
            print(f"{tag}  eval {len(scores)}/{num_episodes}: "
                  f"score {score}", flush=True)
    return scores


def bc_warmup(agent: "Agent", optim: Adam, vec: DiggerVecEnv,
               teacher, cfg: Config, device: torch.device,
               tag: str = "") -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Teacher-driven BC warmup. Thin wrapper around _bc_collect_teacher
    + _bc_train_epochs. Returns the collected (obs, act) so a downstream
    DAGGER loop can append student-collected pairs to it.

    When cfg.bc_value is set and we'll actually run PPO afterwards
    (total_timesteps > 0), the value head is also fit on standardised
    MC returns computed from the warmup rollout, then the critic's last
    linear is rescaled so PPO sees raw-return predictions. Without this,
    PPO starts with V ~= 0 against returns of magnitude ~10-50 and the
    huge initial value loss dominates the shared encoder's gradients,
    pulling the BC-trained features apart (README Lesson 5).

    Why warmup at all: starting PPO + anchor jointly from a random
    encoder pits the BC signal against PG / value / entropy noise from
    update 1 and the encoder ends up half-trained. A clean pretrain
    phase lets the encoder converge on the teacher's decision rule
    first.
    """
    K = cfg.warmup_steps
    if K <= 0 or teacher is None:
        return None, None
    print(f"{tag}warmup: teacher-driven collection of {K} steps",
          flush=True)
    in_ch = cfg.frame_stack * (3 if cfg.color else 1)
    obs_store, act_store, rew_store, done_store = _bc_collect_teacher(
        vec, teacher, K, in_ch, cfg.obs_size, tag=tag)

    # Value warmup only makes sense if PPO is actually going to run
    # afterwards (so the critic head has something to be useful *for*).
    # In BC-only mode (total_timesteps <= 0) we skip it and save the
    # forward/backward passes.
    ret_store: np.ndarray | None = None
    will_run_ppo = cfg.total_timesteps > 0
    if cfg.bc_value and will_run_ppo:
        ret_store = _mc_returns(rew_store, done_store, cfg.gamma)
        n_eps = int(done_store.sum())
        print(f"{tag}warmup: MC returns over {K} steps "
              f"({n_eps} episode-ends): mean {ret_store.mean():.2f}  "
              f"std {ret_store.std():.2f}  min/max "
              f"{ret_store.min():.1f}/{ret_store.max():.1f}", flush=True)

    print(f"{tag}warmup: training {cfg.warmup_epochs} epochs", flush=True)
    stats = _bc_train_epochs(agent, optim, obs_store, act_store,
                              cfg.warmup_epochs, cfg.bc_batch_size,
                              cfg.max_grad_norm, device, cfg.seed, tag=tag,
                              ret_store=ret_store, vf_coef=cfg.vf_coef)

    if ret_store is not None and stats is not None:
        ret_mean, ret_std = stats
        # Absorb the standardisation into the critic's last linear so V
        # outputs raw-scale returns from here on (mirrors bc_pretrain).
        with torch.no_grad():
            agent.critic.weight.mul_(ret_std)
            agent.critic.bias.mul_(ret_std)
            agent.critic.bias.add_(ret_mean)
        print(f"{tag}warmup: rescaled critic head to raw return units "
              f"(mul {ret_std:.2f}, add {ret_mean:.2f})", flush=True)

    return obs_store, act_store


def _make_teacher(name: str):
    """Factory: heuristic policy by name. Caller is responsible for
    calling .reset() between episodes (the rollout loop does this on
    every done flag).
    """
    if not name:
        return None
    factories = {
        "smart":  SmartHeuristic,
        "greedy": GreedyEmerald,
        "dodge":  DodgeMonsters,
    }
    if name not in factories:
        raise SystemExit(
            f"unknown --teacher-policy {name!r}; choose from "
            f"{sorted(factories)} or leave blank to disable")
    return factories[name]()


@dataclass
class Config:
    total_timesteps: int = 1_000_000  # emulator frames (NOT policy steps)
    learning_rate: float = 2.5e-4
    num_steps: int = 128              # policy steps per rollout
    num_envs: int = 1                 # parallel envs (subprocess if >1)
    overlap: bool = False             # act on half the envs while the other half step
    amp: bool = False                 # bf16 autocast + channels_last in the PPO update
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.1
    # clip_vloss reuses clip_coef as the value-update clip range, so with
    # clip_coef=0.1 the critic can only move 0.1 units per epoch toward
    # its target. That is fine when returns are O(1) (Atari sign rewards)
    # but pathological when they aren't. Default off; recipes that want
    # baselines-style value clipping can flip it on and tune clip_coef
    # for both heads at once. See "What Matters in On-Policy RL"
    # (Andrychowicz 2020) -- ablating clip_vloss is roughly neutral when
    # tuned, so off is the safer default.
    clip_vloss: bool = False
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    frame_skip: int = 4
    frame_stack: int = 4
    frame_offsets: tuple = ()         # stacked frames (0 = newest); () = last frame_stack
    obs_size: int = 84
    start_states: str | None = None   # dir of tools/level_states.py states
    start_prob: float = 0.0           # P(an episode starts from one of them)
    archive_every: int = 0            # snapshot own play every N agent steps
    archive_prob: float = 0.0         # P(a reset restores + perturbs one)
    archive_size: int = 200           # snapshots kept per env worker
    archive_perturb: int = 10         # up to N random actions after restore
    color: bool = True                # RGB by default (3*frame_stack channels); --no-color falls back to grayscale
    encoder_width: int = 1            # NatureCNN width multiplier; 2 = ~4x params
    arch: str = "nature"              # nature | impala (encoder)
    aug_shift: int = 0                # BC: random +-N px shift per sample
    separate_critic: bool = False     # give the critic its own NatureCNN encoder
    load_agent: str = ""              # init weights from a saved checkpoint (e.g. a BC-only run)
    save_best: bool = False           # checkpoint whenever rolling mean game score improves
    clip_reward: bool = True
    reward_scale: float = 1.0         # x the per-step reward (with
                                      # --no-clip-reward: score x 0.02 makes
                                      # an emerald 0.5 and a kill 5)
    value_warmup_updates: int = 0     # first N PPO updates fit only the
                                      # critic head (encoder frozen)
    episodic_life: bool = False
    death_penalty: float = 0.0
    ent_coef_final: float | None = None  # if set, linearly anneal ent_coef -> this
    # Behavioural-cloning warmup. If bc_traces is non-empty, pretrain the
    # actor (cross-entropy on human-recorded actions) for bc_epochs *before*
    # PPO starts; with --bc-value, also fit the critic on MC returns from the
    # traces so the random V doesn't immediately wipe out the BC policy.
    bc_traces: tuple[str, ...] = ()
    bc_val: tuple[str, ...] = ()      # held-out traces: per-epoch accuracy
    bc_epochs: int = 5
    bc_batch_size: int = 64
    bc_value: bool = False
    # BC anchor: per PPO minibatch, add bc_anchor_coef * CE(pi(s_demo), a_demo)
    # to the loss. Keeps the policy close to demonstrations while PPO ramps up.
    # Optionally annealed linearly toward bc_anchor_final. Sources:
    #   - bc_traces (offline): labels come from a recorded .npz dataset
    #   - teacher_policy (online/live): every rollout step also queries the
    #     named heuristic on the current symbolic state and stores its
    #     action; the anchor minibatch uses these student-visited
    #     (obs, teacher_action) pairs directly. Avoids the covariate shift
    #     of pure offline BC: the teacher labels states the student
    #     actually reaches during training (DAGGER-style).
    bc_anchor_coef: float = 0.0
    # Search labels (tools/death_labels.py npz): states with a single
    # action label each. label_frac of every anchor minibatch comes from
    # them; only labels whose two halves of rollouts agree are kept.
    label_sets: tuple[str, ...] = ()
    label_frac: float = 0.25
    bc_anchor_final: float | None = None
    teacher_policy: str = ""              # "" | "smart" | "greedy" | "dodge"
    time_penalty: float = 0.0             # subtracted per agent step
    # Survival critic: a second value head on the shared encoder whose
    # only reward is -1 at each death, discounted by surv_gamma (0.998
    # sees ~500 steps, longer than a life; the score critic's 0.99 sees
    # ~100). The policy follows A_score/std + surv_coef * A_surv/std,
    # each normalised on its own, so the score critic is left as is.
    # surv_coef is 0 for the first surv_warmup updates while the head
    # fits. 0 = off (requires --episodic-life).
    surv_coef: float = 0.0
    surv_gamma: float = 0.998
    surv_vf: float = 5.0
    surv_warmup: int = 30
    # BC warmup: before any PPO update, drive the env with the live
    # teacher's action for `warmup_steps` policy steps, recording
    # (pixel_obs, teacher_action) pairs. Then do `warmup_epochs` of
    # pure CE on that buffer. Lets the encoder converge on teacher's
    # decision rule without interference from random PG / value / entropy
    # gradients, which is what makes BC+PPO joint-from-scratch
    # underperform pure-BC on pixels. 0 disables.
    warmup_steps: int = 0
    warmup_epochs: int = 5
    # DAGGER iterations after the initial teacher-driven warmup. Each
    # iter: student drives the env for dagger_collect_steps steps with
    # the teacher labeling every visited state; the new pairs are
    # appended to the dataset and dagger_epochs of CE run on the
    # aggregate. Quick 5-ep mid-eval reports score each iter. Only
    # active in BC-only mode (--total-timesteps 0).
    dagger_iters: int = 0
    dagger_collect_steps: int = 25_000
    dagger_epochs: int = 5
    log_every: int = 1                # updates
    save_every: int = 50              # updates
    device: str = "auto"              # resolved by select_device()
    seed: int = 1
    run_name: str = ""                # if set, checkpoints go to <CKPT>/run_name/


def select_device(force_cpu: bool = False) -> torch.device:
    """Pick the best available accelerator, with a CPU override.

    Delegates to torch.accelerator so we don't enumerate device names here --
    whatever backend (CUDA, MPS, XPU, ...) the torch build supports is what
    we use.
    """
    if force_cpu:
        return torch.device("cpu")
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()
    return torch.device("cpu")


def layer_init(layer: nn.Module, std: float = np.sqrt(2),
               bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    if hasattr(layer, "bias") and layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


def _nature_cnn(in_channels: int, c1: int, c2: int, c3: int, fc: int,
                in_hw: tuple[int, int] = (84, 84)) -> nn.Sequential:
    # Conv output size for an arbitrary input (7x7 at the classic 84x84).
    h, w = in_hw
    for k, st in ((8, 4), (4, 2), (3, 1)):
        h, w = (h - k) // st + 1, (w - k) // st + 1
    return nn.Sequential(
        layer_init(nn.Conv2d(in_channels, c1, 8, stride=4)), nn.ReLU(),
        layer_init(nn.Conv2d(c1, c2, 4, stride=2)), nn.ReLU(),
        layer_init(nn.Conv2d(c2, c3, 3, stride=1)), nn.ReLU(),
        nn.Flatten(),
        layer_init(nn.Linear(c3 * h * w, fc)), nn.ReLU(),
    )


class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class _AttnPool(nn.Module):
    """Head for the IMPALA stages: every cell of the last feature map
    (16x16 at 128 px) becomes a token with a learned position embedding,
    `layers` self-attention blocks let each cell look at every other
    (digger vs monster vs bag, wherever they are), then mean- and
    max-pool. Relational inductive bias (Zambaldi et al. 2018) in place
    of the per-position FC."""

    def __init__(self, ch: int, hw: tuple[int, int], d: int = 64,
                 heads: int = 4, layers: int = 2):
        super().__init__()
        self.proj = nn.Conv2d(ch, d, 1)
        self.pos = nn.Parameter(torch.randn(1, hw[0] * hw[1], d) * 0.02)
        block = nn.TransformerEncoderLayer(
            d, heads, dim_feedforward=2 * d, dropout=0.0,
            batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers,
                                            enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.proj(F.relu(x)).flatten(2).transpose(1, 2) + self.pos
        t = self.norm(self.blocks(t))
        return torch.cat([t.mean(1), t.amax(1)], 1)


class _CoordPool(nn.Module):
    """Head for the IMPALA stages without a per-position FC: append
    x / y coordinate planes to the feature map, mix with a 3x3 conv, then
    global max- and mean-pool. Each channel can learn "thing at position"
    from the coordinates, but the weights are shared across positions."""

    def __init__(self, ch: int, out: int):
        super().__init__()
        self.conv = nn.Conv2d(ch + 2, out, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, _, h, w = x.shape
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([xx, yy]).expand(n, 2, h, w)
        z = F.relu(self.conv(torch.cat([F.relu(x), coords], 1)))
        return torch.cat([z.amax((2, 3)), z.mean((2, 3))], 1)


def _impala_cnn(in_channels: int, width: int, fc: int,
                in_hw: tuple[int, int], head: str = "fc") -> nn.Sequential:
    """IMPALA's residual encoder (Espeholt et al. 2018): three stages
    of conv3x3 + maxpool(3, stride 2) + two residual blocks, 16/32/32
    channels (x width). Stride-1 3x3 convs keep sprite-sized detail that
    NatureCNN's 8x8 stride-4 first layer averages away, and it
    generalises better (Procgen).

    `head` maps the last feature map to the `fc`-d feature:
      fc     flatten -> linear (16x16 grid at 128 px: 2.1M weights)
      pool8  one more max-pool to 8x8 first (0.5M weights)
      coord  _CoordPool: coordinates + shared conv + global pooling
             (no per-position weights)
      attn   _AttnPool: self-attention over the cells + pooling"""
    layers: list[nn.Module] = []
    h, w = in_hw
    ch_in = in_channels
    for ch in (16 * width, 32 * width, 32 * width):
        layers += [nn.Conv2d(ch_in, ch, 3, padding=1),
                   nn.MaxPool2d(3, stride=2, padding=1),
                   _ResBlock(ch), _ResBlock(ch)]
        h, w = (h + 1) // 2, (w + 1) // 2
        ch_in = ch
    if head == "attn":
        layers += [_AttnPool(ch_in, (h, w)),
                   layer_init(nn.Linear(2 * 64, fc)), nn.ReLU()]
        return nn.Sequential(*layers)
    if head == "coord":
        pool = 2 * ch_in * 2
        layers += [_CoordPool(ch_in, 2 * ch_in),
                   layer_init(nn.Linear(pool, fc)), nn.ReLU()]
        return nn.Sequential(*layers)
    if head == "pool8":
        layers.append(nn.MaxPool2d(3, stride=2, padding=1))
        h, w = (h + 1) // 2, (w + 1) // 2
    layers += [nn.ReLU(), nn.Flatten(),
               layer_init(nn.Linear(ch_in * h * w, fc)), nn.ReLU()]
    return nn.Sequential(*layers)


class Agent(nn.Module):
    """NatureCNN trunk + linear actor / critic heads.

    `width` linearly scales conv channels (32->32w, 64->64w) and the FC
    bottleneck (512->512w). width=1 is the classic NatureCNN (~1.7M params);
    width=2 is ~6M params and substantially more representation capacity.

    `separate_critic`: when True, the critic gets its own NatureCNN copy
    instead of sharing the actor's. ~2x params and slightly slower forward,
    but value-loss gradients can no longer corrupt the BC-trained actor
    encoder. Recommended when starting from a BC warmup (see README
    Lesson 5 -- pixel BC+PPO regressed because PPO's value updates pulled
    the shared encoder away from teacher features).
    """

    def __init__(self, num_actions: int, in_channels: int = 4, width: int = 1,
                 separate_critic: bool = False,
                 in_hw: tuple[int, int] = (84, 84), arch: str = "nature",
                 survival: bool = False):
        super().__init__()
        c1, c2, c3, fc = 32 * width, 64 * width, 64 * width, 512 * width
        if arch.startswith("impala"):
            fc = 256 * width
            head = {"impala": "fc", "impala_pool8": "pool8",
                    "impala_coord": "coord", "impala_attn": "attn"}[arch]

            def make():
                return _impala_cnn(in_channels, width, fc, in_hw, head)
        elif arch == "nature":
            def make():
                return _nature_cnn(in_channels, c1, c2, c3, fc, in_hw)
        else:
            raise ValueError(f"unknown arch {arch!r} (nature | impala)")
        self.width = width
        self.separate_critic = separate_critic
        self.encoder = make()
        if separate_critic:
            self.critic_encoder = make()
        else:
            # Alias attribute so .value()/.act() can read the same path
            # regardless of mode; alias is a plain Python reference, not
            # a submodule, so it isn't registered twice in state_dict.
            self.critic_encoder = self.encoder
        self.actor = layer_init(nn.Linear(fc, num_actions), std=0.01)
        self.critic = layer_init(nn.Linear(fc, 1), std=1.0)
        if survival:
            # second critic: discounted -1 at each death (--surv-coef)
            self.surv = layer_init(nn.Linear(fc, 1), std=0.01)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Actor-side encoding. Use this for BC / DAGGER training so
        only the actor encoder receives CE gradients."""
        return self.encoder(x)

    def _critic_encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic_encoder(x)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self._critic_encode(x)).squeeze(-1)

    def act(self, x: torch.Tensor, action: torch.Tensor | None = None):
        z_a = self.encode(x)
        logits = self.actor(z_a)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        z_c = self._critic_encode(x) if self.separate_critic else z_a
        return action, dist.log_prob(action), dist.entropy(), \
            self.critic(z_c).squeeze(-1)


def _decimate_trace(d: dict, factor: int) -> dict:
    """Group every `factor` consecutive samples in a trace into one.

    Used to convert a low-skip trace (e.g. recorded at frame_skip=4) into a
    higher-skip representation (e.g. trainer running at frame_skip=8).
    Keeps the LAST frame/score/lives of each group (matching the env's
    skip-then-snapshot semantics), SUMS rewards across the group, and ORs
    resets so a reset that landed inside the group is preserved.
    """
    n = len(d["frames"])
    trimmed = n - (n % factor)
    frames = d["frames"][:trimmed].reshape(
        -1, factor, *d["frames"].shape[1:])[:, -1]
    actions = d["actions"][:trimmed].reshape(-1, factor)[:, -1]
    raw_rewards = d["raw_rewards"][:trimmed].reshape(-1, factor).sum(axis=1)
    scores = d["scores"][:trimmed].reshape(-1, factor)[:, -1]
    lives = d["lives"][:trimmed].reshape(-1, factor)[:, -1]
    resets = d["resets"][:trimmed].reshape(-1, factor).any(axis=1)
    return {
        "frames":      frames,
        "actions":     actions,
        "raw_rewards": raw_rewards,
        "scores":      scores,
        "lives":       lives,
        "resets":      resets,
        "frame_skip":  int(d["frame_skip"]) * factor,
        "obs_size":    int(d["obs_size"]),
    }


def _load_traces(paths: tuple[str, ...], cfg: Config) -> list[dict]:
    """Load .npz playtraces, decimating skip-mismatched ones at load time."""
    out: list[dict] = []
    for p in paths:
        raw = np.load(p)
        fs = int(raw["frame_skip"])
        os_ = int(raw["obs_size"])
        # Traces predating the color flag are grayscale; we also disambiguate
        # by the stored frame shape just in case.
        trace_color = bool(raw["color"]) if "color" in raw.files \
            else (raw["frames"].ndim == 4)
        if os_ != cfg.obs_size:
            raise ValueError(
                f"{p}: trace obs_size={os_} but trainer uses {cfg.obs_size}")
        if trace_color != cfg.color:
            raise ValueError(
                f"{p}: trace color={trace_color} but trainer color={cfg.color}; "
                "record traces with matching --color setting")
        # Traces predating the R-reset feature won't carry a `resets` array;
        # default to all-False (no resets recorded).
        if "resets" in raw.files:
            resets = raw["resets"].astype(bool)
        else:
            resets = np.zeros(len(raw["actions"]), dtype=bool)
        d = {
            "frames":      raw["frames"],
            "actions":     raw["actions"],
            "raw_rewards": raw["raw_rewards"],
            "scores":      raw["scores"],
            "lives":       raw["lives"],
            "resets":      resets,
            "frame_skip":  fs,
            "obs_size":    os_,
        }
        if fs != cfg.frame_skip:
            if cfg.frame_skip % fs != 0 or cfg.frame_skip < fs:
                raise ValueError(
                    f"{p}: trace frame_skip={fs} not an integer divisor of "
                    f"trainer frame_skip={cfg.frame_skip}; re-record")
            factor = cfg.frame_skip // fs
            before = len(d["frames"])
            d = _decimate_trace(d, factor)
            print(f"  {p}: decimated x{factor} (frame_skip {fs}->{cfg.frame_skip}), "
                  f"{before}->{len(d['frames'])} samples", flush=True)
        d["path"] = p
        out.append(d)
    return out


def _trace_returns(rewards: np.ndarray, lives: np.ndarray,
                   resets: np.ndarray, gamma: float,
                   episodic_life: bool) -> np.ndarray:
    """Compute discounted returns G_t, resetting the bootstrap at episode ends.

    Reset bootstrap when (a) lives drops from >0 to 0 (true game-over),
    (b) `episodic_life` and any life loss, or (c) `resets[t+1]` flags a
    user-triggered emulator reset between t and t+1.
    """
    n = len(rewards)
    returns = np.zeros(n, dtype=np.float32)
    running = 0.0
    for t in range(n - 1, -1, -1):
        if t < n - 1:
            ended = (int(lives[t + 1]) == 0 and int(lives[t]) > 0) or (
                episodic_life and int(lives[t + 1]) < int(lives[t])) or (
                bool(resets[t + 1]))
            if ended:
                running = 0.0
        running = float(rewards[t]) + gamma * running
        returns[t] = running
    return returns


def _build_bc_index(traces: list[dict], cfg: Config
                    ) -> tuple[list[np.ndarray], list[np.ndarray],
                               list[np.ndarray], list[tuple[int, int]]]:
    """Prepare per-trace arrays and a flat (trace_idx, t) sample index.

    Stored in uint8 to keep memory modest; the minibatch loader divides by
    255 on the fly. The first (frame_stack - 1) timesteps of each trace are
    skipped because we can't build a full stack for them.
    """
    per_frames: list[np.ndarray] = []
    per_actions: list[np.ndarray] = []
    per_returns: list[np.ndarray] = []
    index: list[tuple[int, int]] = []

    for i, tr in enumerate(traces):
        frames = tr["frames"]
        actions = tr["actions"].astype(np.int64)
        rewards = tr["raw_rewards"].astype(np.float32).copy()
        lives = tr["lives"]
        resets = tr["resets"]

        if cfg.clip_reward:
            rewards = np.sign(rewards).astype(np.float32)
        if cfg.death_penalty != 0.0:
            died = np.zeros_like(rewards)
            died[1:] = (lives[1:] < lives[:-1]).astype(np.float32)
            rewards = rewards - cfg.death_penalty * died

        returns = _trace_returns(rewards, lives, resets, cfg.gamma,
                                 cfg.episodic_life)

        per_frames.append(frames)
        per_actions.append(actions)
        per_returns.append(returns)
        n = len(frames)
        # Skip stacks that straddle an R-reset: the stack at index t covers
        # frames [t-k+1..t], so a reset on any of (t-k+2)..t would mean
        # pre-reset and post-reset frames are mixed in the same input window.
        # resets[k] = True means a reset happened between sample k-1 and k.
        span = stack_offsets(cfg.frame_stack, cfg.frame_offsets)[0]
        skipped = 0
        for t in range(span, n):
            if bool(resets[t - span + 1:t + 1].any()):
                skipped += 1
                continue
            index.append((i, t))
        if skipped:
            print(f"  bc: skipped {skipped} cross-reset stacks in trace {i}",
                  flush=True)

    return per_frames, per_actions, per_returns, index


def _bc_minibatch(per_frames: list[np.ndarray], per_actions: list[np.ndarray],
                  per_returns: list[np.ndarray] | None,
                  index: list[tuple[int, int]], idxs: np.ndarray,
                  cfg: Config, device: torch.device,
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Materialise a minibatch of (stacked_obs, action, return) from a BC index.

    Channel layout matches FrameStack: frame_stack for gray, frame_stack*3
    for color (RGB triplets laid out frame-by-frame).
    """
    bs = len(idxs)
    offs = stack_offsets(cfg.frame_stack, cfg.frame_offsets)
    channels = cfg.frame_stack * (3 if cfg.color else 1)
    obs = np.empty((bs, channels, cfg.obs_size, cfg.obs_size), dtype=np.uint8)
    acts = np.empty(bs, dtype=np.int64)
    rets = np.empty(bs, dtype=np.float32) if per_returns is not None else None
    for j, ix in enumerate(idxs):
        ti, t = index[ix]
        win = per_frames[ti][[t - o for o in offs]]
        if cfg.color:
            # (stack_k, H, W, 3) -> (stack_k*3, H, W)
            win = win.transpose(0, 3, 1, 2).reshape(
                channels, cfg.obs_size, cfg.obs_size)
        obs[j] = win
        acts[j] = per_actions[ti][t]
        if rets is not None:
            rets[j] = per_returns[ti][t]
    obs_t = torch.from_numpy(obs).to(device).float().mul_(1.0 / 255.0)
    acts_t = torch.from_numpy(acts).to(device)
    rets_t = torch.from_numpy(rets).to(device) if rets is not None else None
    return obs_t, acts_t, rets_t


def random_shift(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Shift each sample by up to `pad` px in x and y (the same shift for
    all of its stacked frames): replicate-pad, then crop at a random
    offset (DrQ, Kostrikov et al. 2020)."""
    n, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    oy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = (oy[:, None] + torch.arange(h, device=x.device))[:, None, :, None]
    cols = (ox[:, None] + torch.arange(w, device=x.device))[:, None, None, :]
    idx = torch.arange(n, device=x.device)[:, None, None, None]
    ch = torch.arange(x.shape[1], device=x.device)[None, :, None, None]
    return xp[idx, ch, rows, cols]


@torch.no_grad()
def bc_val_accuracy(agent: "Agent", val_data: tuple, cfg: Config,
                    device: torch.device) -> tuple[float, float]:
    """Argmax accuracy on held-out traces: overall, and on the steps
    where the teacher's action differs from its previous one (turns,
    shots; where copying the last action is no help)."""
    per_frames, per_actions, _, index = val_data
    agent.eval()
    hit = n = hit_c = n_c = 0
    for start in range(0, len(index), 512):
        idxs = np.arange(start, min(start + 512, len(index)))
        obs_t, acts_t, _ = _bc_minibatch(per_frames, per_actions, None,
                                         index, idxs, cfg, device)
        ok = (agent.actor(agent.encode(obs_t)).argmax(-1) == acts_t).cpu()
        changed = torch.tensor([per_actions[index[i][0]][index[i][1]]
                                != per_actions[index[i][0]][index[i][1] - 1]
                                for i in idxs])
        hit += int(ok.sum()); n += len(idxs)
        hit_c += int(ok[changed].sum()); n_c += int(changed.sum())
    agent.train()
    return hit / max(n, 1), hit_c / max(n_c, 1)


def bc_pretrain(agent: "Agent", optim: Adam, bc_data: tuple,
                cfg: Config, device: torch.device,
                val_data: tuple | None = None) -> None:
    """Cross-entropy on (obs, action). Optionally MSE on critic vs MC return.

    Shares the PPO optimiser so Adam state carries over into the main loop.
    """
    per_frames, per_actions, per_returns, index = bc_data
    M = len(index)
    if M == 0:
        print("bc: no usable samples in traces; skipping", flush=True)
        return

    # Returns are in raw point units (~50..8000 in Digger). Regressing the
    # critic on them with the default vf_coef=0.5 produces a v_loss that
    # dwarfs the cross-entropy by ~4 orders of magnitude, so Adam learns the
    # critic and basically ignores the actor. Train V against standardised
    # targets, then absorb (mean, std) into the critic head so PPO sees a
    # raw-scale predictor.
    if cfg.bc_value:
        sampled_at = np.array([per_returns[i][t] for i, t in index],
                              dtype=np.float32)
        ret_mean = float(sampled_at.mean())
        ret_std = float(sampled_at.std()) + 1e-6
        norm_returns = [(r - ret_mean) / ret_std for r in per_returns]
    else:
        ret_mean = 0.0
        ret_std = 1.0
        norm_returns = per_returns

    extra = ""
    if cfg.bc_value:
        extra = f", +value head (returns N({ret_mean:.1f}, {ret_std:.1f}))"
    print(f"bc: {M} samples ({cfg.bc_epochs} epochs, "
          f"batch={cfg.bc_batch_size}{extra})", flush=True)

    rng = np.random.default_rng(cfg.seed)
    best = (-1.0, None)                       # (val acc, agent state)

    for epoch in range(cfg.bc_epochs):
        perm = rng.permutation(M)
        ce_sum = 0.0
        v_sum = 0.0
        acc_sum = 0.0
        nb = 0
        for start in range(0, M, cfg.bc_batch_size):
            mb = perm[start:start + cfg.bc_batch_size]
            obs_t, acts_t, rets_t = _bc_minibatch(
                per_frames, per_actions, norm_returns, index, mb, cfg, device)
            if cfg.aug_shift:
                obs_t = random_shift(obs_t, cfg.aug_shift)
            z = agent.encode(obs_t)
            logits = agent.actor(z)
            ce = F.cross_entropy(logits, acts_t)
            loss = ce
            v_val = 0.0
            if cfg.bc_value:
                v = agent.critic(z).squeeze(-1)
                v_loss = 0.5 * (v - rets_t).pow(2).mean()
                loss = loss + cfg.vf_coef * v_loss
                v_val = v_loss.item()
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optim.step()
            with torch.no_grad():
                acc_sum += (logits.argmax(-1) == acts_t).float().mean().item()
            ce_sum += ce.item()
            v_sum += v_val
            nb += 1
        tail = f"  v_mse_norm {v_sum / nb:.3f}" if cfg.bc_value else ""
        if val_data is not None:
            va, va_c = bc_val_accuracy(agent, val_data, cfg, device)
            tail += f"  val acc {va:.3f}  at changes {va_c:.3f}"
            if va > best[0]:
                best = (va, {k: v.detach().clone()
                             for k, v in agent.state_dict().items()})
        print(f"  bc epoch {epoch + 1}/{cfg.bc_epochs}  "
              f"ce {ce_sum / nb:.3f}  acc {acc_sum / nb:.3f}{tail}",
              flush=True)
    if best[1] is not None:
        agent.load_state_dict(best[1])
        print(f"  bc: kept the best epoch (val acc {best[0]:.3f})",
              flush=True)

    # Absorb the (mean, std) normalisation into the critic's last linear so
    # V outputs raw-scale returns from here on. V(s) = w·z + b learned to
    # predict (G - mean)/std, so de-normalised V is std*(w·z + b) + mean.
    if cfg.bc_value:
        with torch.no_grad():
            agent.critic.weight.mul_(ret_std)
            agent.critic.bias.mul_(ret_std)
            agent.critic.bias.add_(ret_mean)
        print(f"  bc: rescaled critic head to raw return units "
              f"(mul {ret_std:.2f}, add {ret_mean:.2f})", flush=True)


def parse_args() -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--total-timesteps", type=int, default=Config.total_timesteps)
    p.add_argument("--force-cpu", action="store_true",
                   help="force CPU even if a CUDA/MPS accelerator is available")
    p.add_argument("--lr", type=float, default=Config.learning_rate)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--gamma", type=float, default=Config.gamma,
                   help="discount; 0.995 looks ~200 steps ahead vs ~100")
    p.add_argument("--num-steps", type=int, default=Config.num_steps)
    p.add_argument("--num-envs", type=int, default=Config.num_envs,
                   help="parallel envs (subprocess workers if >1)")
    p.add_argument("--amp", action="store_true",
                   help="bf16 autocast and channels_last for the PPO update")
    p.add_argument("--overlap", action="store_true",
                   help="split the envs in two groups and run the policy on "
                        "one while the other's emulators step")
    p.add_argument("--frame-skip", type=int, default=Config.frame_skip)
    p.add_argument("--frame-stack", type=int, default=Config.frame_stack)
    p.add_argument("--frame-offsets", default="",
                   help="comma list of past frames to stack, 0 = newest, "
                        "e.g. 0,1,2,3,6,10,16,24 (overrides --frame-stack). "
                        "With --load-agent from a shorter stack, the new "
                        "frames' input weights start at zero")
    p.add_argument("--save-every", type=int, default=Config.save_every)
    p.add_argument("--no-anneal-lr", action="store_true")
    p.add_argument("--clip-reward", default=Config.clip_reward,
                   action=argparse.BooleanOptionalAction,
                   help="report sign(reward) to the agent (default on). "
                        "Raw score deltas (+25 emerald / +250 kill) are O(100), "
                        "which makes the value head dominate gradients with the "
                        "default vf_coef and clip_coef. --no-clip-reward feeds "
                        "raw deltas through.")
    p.add_argument("--episodic-life", action="store_true",
                   help="emit done=True on every life loss, not just game over")
    p.add_argument("--ent-coef", type=float, default=Config.ent_coef,
                   help="entropy bonus weight (default 0.01; bump to 0.05-0.1 to fight collapse)")
    p.add_argument("--ent-coef-final", type=float, default=None,
                   help="linearly anneal entropy bonus toward this value over training")
    p.add_argument("--death-penalty", type=float, default=Config.death_penalty,
                   help="subtract this from reward on every life loss (default 0)")
    p.add_argument("--start-states", type=str, default=None,
                   help="dir of level states (tools/level_states.py); "
                        "episodes start from them with --start-prob")
    p.add_argument("--archive-every", type=int, default=Config.archive_every,
                   help="snapshot each env's own play every N agent steps "
                        "into a per-worker archive (0 = off)")
    p.add_argument("--archive-prob", type=float, default=Config.archive_prob,
                   help="probability a reset (also after a death) restores "
                        "an archived state instead; snapshots just before "
                        "a death are drawn 4x as often")
    p.add_argument("--archive-size", type=int, default=Config.archive_size)
    p.add_argument("--archive-perturb", type=int,
                   default=Config.archive_perturb,
                   help="random actions played after an archive restore "
                        "(0..N, uniformly)")
    p.add_argument("--start-prob", type=float, default=Config.start_prob,
                   help="probability an episode starts from a saved "
                        "level state instead of level 1")
    p.add_argument("--bc-traces", type=str, nargs="+", default=[],
                   help="one or more .npz playtraces from play.py "
                        "--record-playtrace; if set, BC-pretrain the actor "
                        "before PPO starts")
    p.add_argument("--obs-size", type=int, default=Config.obs_size,
                   help="square frame size the agent sees (traces must "
                        "match: collect.py --pixel-size)")
    p.add_argument("--reward-scale", type=float, default=Config.reward_scale,
                   help="multiply each step's reward (use with "
                        "--no-clip-reward, e.g. 0.02)")
    p.add_argument("--value-warmup-updates", type=int,
                   default=Config.value_warmup_updates,
                   help="first N PPO updates train only the critic head")
    p.add_argument("--bc-val", type=str, nargs="+", default=[],
                   help="held-out traces: report accuracy after every BC "
                        "epoch and keep the best epoch")
    p.add_argument("--bc-epochs", type=int, default=Config.bc_epochs,
                   help="behavioural-cloning epochs over the traces (default 5)")
    p.add_argument("--bc-batch-size", type=int, default=Config.bc_batch_size)
    p.add_argument("--bc-value", action="store_true",
                   help="also fit the critic on MC returns from the traces "
                        "during BC pretrain (recommended; otherwise a random "
                        "V can wipe out the BC policy on the first PPO update)")
    p.add_argument("--bc-anchor-coef", type=float,
                   default=Config.bc_anchor_coef,
                   help="anchor weight for an extra CE(pi(s_demo), a_demo) "
                        "loss added to every PPO minibatch (default 0 = off). "
                        "Try 0.1-1.0 to keep PPO from drifting off BC.")
    p.add_argument("--label-sets", nargs="*", default=[],
                   help="tools/death_labels.py npz files mixed into the "
                        "BC anchor (consistent labels only)")
    p.add_argument("--label-frac", type=float, default=Config.label_frac,
                   help="fraction of each anchor minibatch from --label-sets")
    p.add_argument("--bc-anchor-final", type=float, default=None,
                   help="if set, linearly anneal the BC anchor coef toward "
                        "this value across training")
    p.add_argument("--teacher-policy", type=str, default="",
                   choices=["", "smart", "greedy", "dodge"],
                   help="if set, query this heuristic teacher on every "
                        "rollout step and use its action as the BC-anchor "
                        "label for that state (online DAGGER-style). "
                        "Requires num_envs=1.")
    p.add_argument("--surv-coef", type=float, default=Config.surv_coef,
                   help="weight of the survival critic's advantage (0 = "
                        "off); see Config.surv_coef")
    p.add_argument("--surv-gamma", type=float, default=Config.surv_gamma)
    p.add_argument("--surv-vf", type=float, default=Config.surv_vf,
                   help="loss weight of the survival critic")
    p.add_argument("--surv-warmup", type=int, default=Config.surv_warmup)
    p.add_argument("--time-penalty", type=float, default=Config.time_penalty,
                   help="constant subtracted from reward every agent step; "
                        "pairs with --death-penalty to discourage stalling.")
    p.add_argument("--warmup-steps", type=int, default=Config.warmup_steps,
                   help="if --teacher-policy is set and this is >0, "
                        "drive the env with the teacher for this many "
                        "policy steps before PPO starts; the buffered "
                        "(obs, teacher_action) pairs are then used for "
                        "--warmup-epochs of pure CE on the actor.")
    p.add_argument("--warmup-epochs", type=int, default=Config.warmup_epochs,
                   help="number of CE passes over the warmup buffer.")
    p.add_argument("--dagger-iters", type=int, default=Config.dagger_iters,
                   help="number of DAGGER iterations after the warmup. "
                        "Each iter: student drives env, teacher labels, "
                        "pairs appended to dataset, --dagger-epochs CE.")
    p.add_argument("--dagger-collect-steps", type=int,
                   default=Config.dagger_collect_steps,
                   help="student-driven steps collected per DAGGER iter.")
    p.add_argument("--dagger-epochs", type=int, default=Config.dagger_epochs,
                   help="CE epochs per DAGGER iter on the aggregated set.")
    p.add_argument("--arch", choices=("nature", "impala", "impala_pool8",
                                      "impala_coord", "impala_attn"),
                   default=Config.arch, help="pixel encoder")
    p.add_argument("--aug-shift", type=int, default=Config.aug_shift,
                   help="BC: shift each training sample by up to N px "
                        "(replicate-padded random crop; DrQ-style)")
    p.add_argument("--encoder-width", type=int, default=Config.encoder_width,
                   help="NatureCNN channel/FC width multiplier (default 1 = "
                        "~1.7M params; 2 = ~6M params for richer encoder)")
    p.add_argument("--load-agent", type=str, default=Config.load_agent,
                   help="initialise the agent from a saved checkpoint "
                        "(e.g. data/checkpoints/<run>/ppo_digger_bc_only.pt) "
                        "before warmup/PPO. With --separate-critic the "
                        "critic encoder is seeded from the checkpoint's "
                        "actor encoder when the checkpoint has a shared "
                        "trunk.")
    p.add_argument("--save-best", action="store_true",
                   help="whenever the rolling mean of the last 10 finished-"
                        "game scores improves, save ppo_digger_best.pt "
                        "(snake lesson: final != best under PPO noise)")
    p.add_argument("--separate-critic", action="store_true",
                   help="give the critic its own NatureCNN copy (~2x params) "
                        "so value-loss gradients can't pull the BC-trained "
                        "actor encoder away from teacher features. Recommended "
                        "when running PPO on top of a BC warmup -- see "
                        "README Lesson 5.")
    p.add_argument("--color", default=Config.color,
                   action=argparse.BooleanOptionalAction,
                   help="feed RGB to the encoder (3*frame_stack channels). "
                        "Default on; --no-color falls back to grayscale. "
                        "Must match the trace's color flag when using --bc-traces.")
    p.add_argument("--run-name", type=str, default="",
                   help="subdir under data/checkpoints/ for this run; needed "
                        "to run several train_pixel invocations in parallel "
                        "without checkpoint filename collisions")
    a = p.parse_args()
    offs = [int(o) for o in a.frame_offsets.split(",") if o.strip()]
    return Config(
        total_timesteps=a.total_timesteps,
        device=str(select_device(a.force_cpu)),
        learning_rate=a.lr, seed=a.seed, gamma=a.gamma,
        num_steps=a.num_steps, num_envs=a.num_envs, overlap=a.overlap, amp=a.amp,
        frame_skip=a.frame_skip,
        frame_stack=(len(stack_offsets(0, offs)) if offs else a.frame_stack),
        frame_offsets=stack_offsets(0, offs) if offs else (),
        save_every=a.save_every, anneal_lr=not a.no_anneal_lr,
        clip_reward=bool(a.clip_reward), episodic_life=a.episodic_life,
        reward_scale=a.reward_scale, obs_size=a.obs_size,
        value_warmup_updates=a.value_warmup_updates,
        ent_coef=a.ent_coef, ent_coef_final=a.ent_coef_final,
        death_penalty=a.death_penalty,
        bc_traces=tuple(a.bc_traces), bc_val=tuple(a.bc_val),
        bc_epochs=a.bc_epochs,
        bc_batch_size=a.bc_batch_size, bc_value=a.bc_value,
        bc_anchor_coef=a.bc_anchor_coef, bc_anchor_final=a.bc_anchor_final,
        label_sets=tuple(a.label_sets), label_frac=a.label_frac,
        teacher_policy=a.teacher_policy,
        time_penalty=a.time_penalty,
        surv_coef=a.surv_coef, surv_gamma=a.surv_gamma, surv_vf=a.surv_vf,
        surv_warmup=a.surv_warmup,
        warmup_steps=a.warmup_steps,
        warmup_epochs=a.warmup_epochs,
        dagger_iters=a.dagger_iters,
        dagger_collect_steps=a.dagger_collect_steps,
        dagger_epochs=a.dagger_epochs,
        start_states=a.start_states, start_prob=a.start_prob,
        archive_every=a.archive_every, archive_prob=a.archive_prob,
        archive_size=a.archive_size, archive_perturb=a.archive_perturb,
        color=a.color, encoder_width=a.encoder_width,
        arch=a.arch, aug_shift=a.aug_shift,
        separate_critic=a.separate_critic, load_agent=a.load_agent,
        save_best=a.save_best, run_name=a.run_name,
    )


def _widen_first_conv(sd: dict, own: dict, tag: str) -> dict:
    """Load a checkpoint trained on a shorter frame stack: its first
    conv sees the newest frames, which come last in the stack, so the
    extra older frames are prepended with zero weights. The widened
    agent then acts exactly as the loaded one until it learns to use
    them."""
    for k, w in sd.items():
        if (w.dim() == 4 and k in own and own[k].dim() == 4
                and own[k].shape[1] > w.shape[1]):
            extra = own[k].shape[1] - w.shape[1]
            sd[k] = torch.cat([w.new_zeros(w.shape[0], extra,
                                           *w.shape[2:]), w], 1)
            print(f"{tag}load-agent: {k} widened {w.shape[1]} -> "
                  f"{own[k].shape[1]} input channels (new ones zero)",
                  flush=True)
    return sd


def main() -> None:
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    ckpt_dir = CKPT_DIR / cfg.run_name if cfg.run_name else CKPT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tag = f"[{cfg.run_name}] " if cfg.run_name else ""
    print(f"{tag}device={device} cfg={cfg}", flush=True)

    env_kwargs = dict(max_steps=10**9, clip_reward=cfg.clip_reward,
                      episodic_life=cfg.episodic_life,
                      death_penalty=cfg.death_penalty,
                      start_states=cfg.start_states,
                      start_prob=cfg.start_prob,
                      archive_every=cfg.archive_every * cfg.frame_skip,
                      archive_prob=cfg.archive_prob,
                      archive_size=cfg.archive_size,
                      archive_perturb=cfg.archive_perturb)
    vec = DiggerVecEnv(num_envs=cfg.num_envs, frame_skip=cfg.frame_skip,
                       frame_stack=cfg.frame_stack, obs_size=cfg.obs_size,
                       color=cfg.color, env_kwargs=env_kwargs,
                       frame_offsets=cfg.frame_offsets)
    in_ch = cfg.frame_stack * (3 if cfg.color else 1)
    agent = Agent(num_actions=DiggerEnv.NUM_ACTIONS,
                  in_channels=in_ch,
                  width=cfg.encoder_width,
                  separate_critic=cfg.separate_critic,
                  in_hw=(cfg.obs_size, cfg.obs_size),
                  arch=cfg.arch, survival=cfg.surv_coef > 0).to(device)
    if cfg.surv_coef > 0:
        assert cfg.episodic_life, "--surv-coef needs --episodic-life"
    n_params = sum(p.numel() for p in agent.parameters())
    print(f"{tag}agent: width={cfg.encoder_width}, in_ch={in_ch} "
          f"({'color' if cfg.color else 'gray'}), params={n_params:,}  "
          f"num_envs={cfg.num_envs}", flush=True)

    if cfg.load_agent:
        ckpt = torch.load(cfg.load_agent, map_location=device,
                          weights_only=False)
        sd = _widen_first_conv(ckpt["agent"], agent.state_dict(), tag)
        missing, unexpected = agent.load_state_dict(sd, strict=False)
        if unexpected:
            raise SystemExit(f"--load-agent: unexpected keys {unexpected}")
        # A BC-only checkpoint trained without --separate-critic has no
        # critic_encoder.*; seed the critic's encoder with the (BC-trained)
        # actor encoder instead of leaving it at random init.
        missing = [k for k in missing if not k.startswith("surv.")]
        ce_missing = [k for k in missing if k.startswith("critic_encoder.")]
        if ce_missing:
            if len(ce_missing) != len(missing):
                raise SystemExit(f"--load-agent: missing keys {missing}")
            agent.critic_encoder.load_state_dict(agent.encoder.state_dict())
            print(f"{tag}load-agent: critic_encoder seeded from actor "
                  f"encoder (checkpoint had shared trunk)", flush=True)
        elif missing:
            raise SystemExit(f"--load-agent: missing keys {missing}")
        print(f"{tag}load-agent: initialised from {cfg.load_agent} "
              f"(saved at step {ckpt.get('step', '?')})", flush=True)

    optim = Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)

    bc_data = None
    if cfg.bc_traces:
        traces = _load_traces(cfg.bc_traces, cfg)
        bc_data = _build_bc_index(traces, cfg)
        val_data = (_build_bc_index(_load_traces(cfg.bc_val, cfg), cfg)
                    if cfg.bc_val else None)
        if cfg.bc_epochs > 0:
            bc_pretrain(agent, optim, bc_data, cfg, device, val_data)
    anchor_rng = np.random.default_rng(cfg.seed + 17)
    lab_obs = lab_y = None
    if cfg.label_sets:
        lo, ly = [], []
        for f in cfg.label_sets:
            z = np.load(f)
            V = z["V"]
            tried = ~np.isnan(V[:, :, 0])
            h = V.shape[2] // 2
            with np.errstate(all="ignore"):
                m1 = np.where(tried, np.nanmean(V[:, :, :h], 2), -np.inf)
                m2 = np.where(tried, np.nanmean(V[:, :, h:], 2), -np.inf)
            keep = (z["gap"] >= 2.0) & (m1.argmax(1) == m2.argmax(1))
            lo.append(z["obs"][keep])
            ly.append(z["best"][keep])
        lab_obs, lab_y = np.concatenate(lo), np.concatenate(ly).astype(np.int64)
        print(f"{tag}search labels: {len(lab_y)} "
              f"(per action {np.bincount(lab_y, minlength=6).tolist()})",
              flush=True)

    # Live teacher labeling. Required by --teacher-policy. Only the
    # in-process (num_envs=1) path exposes the underlying DiggerEnv so
    # we can call extract_state_ram() on its RAM for the current
    # state right before the student picks its action.
    teacher = None
    if cfg.teacher_policy:
        if cfg.num_envs != 1:
            raise SystemExit(
                "--teacher-policy requires num_envs=1 (libretro singleton + "
                "in-process state access)")
        teacher = _make_teacher(cfg.teacher_policy)
        print(f"{tag}live teacher: {cfg.teacher_policy} "
              f"(per-step CV + heuristic; expect ~30-50% slower steps)",
              flush=True)
    anchor_active = (cfg.bc_anchor_coef > 0
                     and (bc_data is not None or teacher is not None))

    # Pure-CE warmup on teacher-driven rollouts. Must run *after*
    # agent + optim are constructed and *before* the PPO rollout
    # buffers / state are set up, because it advances the env.
    # Returns the dataset so the BC-only / DAGGER path below can
    # aggregate student-collected pairs on top of it.
    warmup_obs, warmup_act = (None, None)
    if cfg.warmup_steps > 0:
        warmup_obs, warmup_act = bc_warmup(
            agent, optim, vec, teacher, cfg, device, tag=tag)

    # BC-only mode: --total-timesteps 0 (or negative) means "skip PPO
    # entirely, the warmup [+ optional DAGGER iterations] is the whole
    # training." Quick-eval the resulting policy under the same
    # stochastic sampling PPO would use, then save and exit.
    if cfg.total_timesteps <= 0:
        if cfg.warmup_steps <= 0 and not (cfg.bc_traces and cfg.bc_epochs > 0):
            raise SystemExit("--total-timesteps 0 requires --warmup-steps > 0 "
                             "or --bc-traces with --bc-epochs > 0 "
                             "(otherwise the agent is untrained)")

        # DAGGER iterations: student visits states, teacher labels them,
        # we aggregate and re-train. Fixes pure BC's covariate shift.
        obs_store, act_store = warmup_obs, warmup_act
        in_ch = cfg.frame_stack * (3 if cfg.color else 1)
        for it in range(cfg.dagger_iters):
            K = cfg.dagger_collect_steps
            print(f"{tag}DAGGER iter {it+1}/{cfg.dagger_iters}: "
                  f"student-driven collect of {K} steps", flush=True)
            new_obs, new_act = _bc_collect_student(
                agent, vec, teacher, K, device, in_ch, cfg.obs_size,
                tag=tag)
            obs_store = np.concatenate([obs_store, new_obs], axis=0)
            act_store = np.concatenate([act_store, new_act], axis=0)
            del new_obs, new_act
            print(f"{tag}DAGGER iter {it+1}: aggregated dataset "
                  f"size {len(act_store):,}", flush=True)
            print(f"{tag}DAGGER iter {it+1}: training "
                  f"{cfg.dagger_epochs} epochs", flush=True)
            _bc_train_epochs(agent, optim, obs_store, act_store,
                              cfg.dagger_epochs, cfg.bc_batch_size,
                              cfg.max_grad_norm, device,
                              cfg.seed + it + 1, tag=tag)
            print(f"{tag}DAGGER iter {it+1}: mid-eval (5 eps)", flush=True)
            mid = _bc_eval(agent, vec, 5, device, tag=tag)
            arr_mid = np.array(mid, dtype=np.int32)
            print(f"{tag}DAGGER iter {it+1} mid-eval: mean "
                  f"{arr_mid.mean():.0f}  max {arr_mid.max()}", flush=True)

        n_eval = 10
        print(f"{tag}bc-only: final evaluation ({n_eval} episodes)",
              flush=True)
        eval_scores = _bc_eval(agent, vec, n_eval, device, tag=tag)
        arr = np.array(eval_scores, dtype=np.int32)
        print(f"{tag}bc-only eval: mean {arr.mean():.0f}  "
              f"median {int(np.median(arr))}  min/max {arr.min()}/{arr.max()}",
              flush=True)
        vec.close()
        final = ckpt_dir / "ppo_digger_bc_only.pt"
        torch.save({"agent": agent.state_dict(), "step": 0,
                    "config": cfg.__dict__,
                    "eval_scores": eval_scores,
                    "dataset_size": len(act_store) if act_store is not None else 0,
                    }, final)
        print(f"{tag}bc-only done. saved {final}", flush=True)
        return

    # Rollout storage: (N, B, ...) so we can stack per-env trajectories,
    # then flatten to (N*B, ...) for minibatch sampling.
    N, B = cfg.num_steps, cfg.num_envs
    obs_buf = torch.zeros(N, B, in_ch, cfg.obs_size, cfg.obs_size, device=device)
    act_buf = torch.zeros(N, B, dtype=torch.long, device=device)
    logp_buf = torch.zeros(N, B, device=device)
    rew_buf = torch.zeros(N, B, device=device)
    done_buf = torch.zeros(N, B, device=device)
    val_buf = torch.zeros(N, B, device=device)
    surv_rew_buf = torch.zeros(N, B, device=device)   # -1 at each death
    surv_adv_std = None                               # running std of A_surv
    # Teacher's chosen action at each rollout state. Sentinel -1 means
    # "no label" (only happens if teacher is None; never indexed in
    # that case).
    teacher_buf = torch.full((N, B), -1, dtype=torch.long, device=device)

    # --overlap: two env groups stepped in turn (see the rollout)
    groups = ([slice(0, B // 2), slice(B // 2, B)]
              if cfg.overlap and B >= 2 and teacher is None
              else [slice(0, B)])
    obs_np = vec.reset()  # (B, k, H, W) uint8
    obs_t = torch.from_numpy(obs_np).to(device).float().mul_(1.0 / 255.0)
    done_t = torch.zeros(B, device=device)

    global_step = 0
    update = 0
    t_roll = t_learn = 0.0      # seconds in rollouts / updates, for the log
    # --amp: bf16 autocast for the PPO update's forward passes; with
    # channels_last weights about 1.4x faster per minibatch on MPS.
    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16,
                              enabled=cfg.amp)
    if cfg.amp:
        agent.to(memory_format=torch.channels_last)
    ep_returns_per_env = np.zeros(B, dtype=np.float32)
    ep_lengths_per_env = np.zeros(B, dtype=np.int64)
    ep_returns: collections.deque[float] = collections.deque(maxlen=20)
    # Full-game scores (real_done only -- with episodic_life the per-life
    # dones carry cumulative partial scores). Drives --save-best.
    game_scores: collections.deque[float] = collections.deque(maxlen=10)
    best_score_mean = -float("inf")
    t0 = time.monotonic()

    while global_step < cfg.total_timesteps:
        update += 1
        frac_remaining = max(0.0, 1.0 - global_step / cfg.total_timesteps)
        if cfg.anneal_lr:
            optim.param_groups[0]["lr"] = frac_remaining * cfg.learning_rate
        if cfg.ent_coef_final is not None:
            current_ent_coef = (cfg.ent_coef_final
                                + frac_remaining * (cfg.ent_coef - cfg.ent_coef_final))
        else:
            current_ent_coef = cfg.ent_coef
        if cfg.bc_anchor_final is not None:
            current_anchor = (cfg.bc_anchor_final
                              + frac_remaining * (cfg.bc_anchor_coef - cfg.bc_anchor_final))
        else:
            current_anchor = cfg.bc_anchor_coef

        t_phase = time.monotonic()
        # ---- Rollout ----
        def act_group(step: int, sl: slice) -> np.ndarray:
            obs_buf[step, sl] = obs_t[sl]
            done_buf[step, sl] = done_t[sl]

            # Live teacher labeling: read the game state from RAM
            # *before* the student acts, query the heuristic, and stash
            # its action as the BC-anchor label for this rollout state.
            if teacher is not None:
                sym_state = extract_state_ram(
                    vec._env._core.read_memory_region(0))
                t_action = int(teacher(sym_state))
                teacher_buf[step, 0] = t_action

            with torch.no_grad():
                action, logp, _, value = agent.act(obs_t[sl])
            act_buf[step, sl] = action
            logp_buf[step, sl] = logp
            val_buf[step, sl] = value
            return action.cpu().numpy()

        def absorb(step: int, sl: slice, obs_np, rewards, dones, infos):
            nonlocal global_step
            global_step += cfg.frame_skip * len(dones)
            rewards = rewards * cfg.reward_scale
            if cfg.time_penalty > 0:
                rewards = rewards - cfg.time_penalty
            rew_buf[step, sl] = torch.from_numpy(rewards).to(device)
            surv_rew_buf[step, sl] = -torch.from_numpy(
                dones.astype(np.float32)).to(device)
            ep_returns_per_env[sl] += rewards
            ep_lengths_per_env[sl] += cfg.frame_skip

            for j, d in enumerate(dones):
                i = (sl.start or 0) + j
                if d:
                    ep_returns.append(float(ep_returns_per_env[i]))
                    print(f"{tag}  ep_end env={i} return={ep_returns_per_env[i]:.0f} "
                          f"length={ep_lengths_per_env[i]} "
                          f"score={infos[j].get('score', 0)} "
                          f"lives={infos[j].get('lives', 0)}", flush=True)
                    ep_returns_per_env[i] = 0.0
                    ep_lengths_per_env[i] = 0
                    if bool(infos[j].get("real_done", d)):
                        game_scores.append(float(infos[j].get("score", 0)))
                    if teacher is not None:
                        teacher.reset()

            done_t[sl] = torch.from_numpy(dones.astype(np.float32)).to(device)
            obs_t[sl] = torch.from_numpy(obs_np).to(device).float().mul_(1.0 / 255.0)

        if len(groups) == 1:
            for step in range(N):
                absorb(step, groups[0],
                       *vec.step(act_group(step, groups[0])))
        else:
            # Pipelined: while one group's emulators run, the policy acts
            # on the other. Each env still sees the same step sequence.
            for step in range(N):
                for sl in groups:
                    if step > 0:
                        absorb(step - 1, sl, *vec.step_wait(sl))
                    vec.step_async(act_group(step, sl), sl)
            for sl in groups:
                absorb(N - 1, sl, *vec.step_wait(sl))

        t_roll += time.monotonic() - t_phase
        t_phase = time.monotonic()
        # ---- Pre-update diagnostics on the full rollout (N*B samples) ----
        flat_obs = obs_buf.reshape(-1, *obs_buf.shape[2:])
        flat_act = act_buf.reshape(-1)
        with torch.no_grad():
            buf_z = agent.encode(flat_obs)
            buf_logits = agent.actor(buf_z)
            if cfg.surv_coef > 0:
                sval_buf = agent.surv(buf_z).squeeze(-1).float().reshape(N, B)
                next_sval = agent.surv(agent.encode(obs_t)).squeeze(-1).float()
            del buf_z
            buf_log_probs = F.log_softmax(buf_logits, dim=-1)
            buf_probs = buf_log_probs.exp()
            buf_entropy = -(buf_probs * buf_log_probs).sum(-1)
            buf_spread = (buf_logits.max(-1).values - buf_logits.min(-1).values)

        ent_buf_mean = buf_entropy.mean().item()
        ent_buf_p10 = buf_entropy.quantile(0.1).item()
        spread_mean = buf_spread.mean().item()

        act_counts = torch.bincount(flat_act, minlength=DiggerEnv.NUM_ACTIONS).float()
        act_dist = act_counts / act_counts.sum()
        top_act_idx = int(act_dist.argmax().item())
        top_act_frac = act_dist.max().item()

        collapse_signals = []
        if top_act_frac > 0.85:
            collapse_signals.append(f"action {top_act_idx} = {top_act_frac:.0%}")
        if ent_buf_p10 < 0.05:
            collapse_signals.append(f"ent_p10 = {ent_buf_p10:.3f}")
        if spread_mean > 15.0:
            collapse_signals.append(f"logit_spread = {spread_mean:.1f}")

        # ---- GAE per env ----
        with torch.no_grad():
            next_value = agent.value(obs_t)
            advantages = torch.zeros_like(rew_buf)
            lastgae = torch.zeros(B, device=device)
            for t in reversed(range(N)):
                if t == N - 1:
                    next_nonterminal = 1.0 - done_t
                    next_v = next_value
                else:
                    next_nonterminal = 1.0 - done_buf[t + 1]
                    next_v = val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * next_v * next_nonterminal - val_buf[t]
                lastgae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * lastgae
                advantages[t] = lastgae
            returns = advantages + val_buf
            if cfg.surv_coef > 0:
                s_adv = torch.zeros_like(rew_buf)
                lastgae = torch.zeros(B, device=device)
                for t in reversed(range(N)):
                    if t == N - 1:
                        nnt, nv = 1.0 - done_t, next_sval
                    else:
                        nnt, nv = 1.0 - done_buf[t + 1], sval_buf[t + 1]
                    delta = surv_rew_buf[t] + cfg.surv_gamma * nv * nnt - sval_buf[t]
                    lastgae = delta + cfg.surv_gamma * cfg.gae_lambda * nnt * lastgae
                    s_adv[t] = lastgae
                s_ret = (s_adv + sval_buf).reshape(-1)
                sd_now = float(s_adv.std())
                surv_adv_std = (sd_now if surv_adv_std is None
                                else 0.95 * surv_adv_std + 0.05 * sd_now)
                beta = cfg.surv_coef if update > cfg.surv_warmup else 0.0
                flat_sadv = (s_adv - s_adv.mean()).reshape(-1) / (surv_adv_std + 1e-8)

        # ---- PPO update over flattened (N*B, ...) samples ----
        flat_logp = logp_buf.reshape(-1)
        flat_val = val_buf.reshape(-1)
        flat_adv = advantages.reshape(-1)
        flat_ret = returns.reshape(-1)
        total = N * B
        b_inds = np.arange(total)
        clipfracs = []
        approx_kls = []
        for epoch in range(cfg.update_epochs):
            np.random.shuffle(b_inds)
            mb_size = total // cfg.num_minibatches
            for start in range(0, total, mb_size):
                mb = b_inds[start:start + mb_size]
                with amp():
                    if cfg.surv_coef > 0 and not agent.separate_critic:
                        z_mb = agent.encode(flat_obs[mb])
                        dist = Categorical(logits=agent.actor(z_mb))
                        new_logp = dist.log_prob(flat_act[mb])
                        entropy = dist.entropy()
                        new_val = agent.critic(z_mb).squeeze(-1)
                    else:
                        z_mb = None
                        _, new_logp, entropy, new_val = agent.act(flat_obs[mb], flat_act[mb])
                    new_logp, entropy, new_val = (new_logp.float(), entropy.float(),
                                                  new_val.float())
                    ratio = (new_logp - flat_logp[mb]).exp()

                    mb_adv = flat_adv[mb]
                    if cfg.norm_adv:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    if cfg.surv_coef > 0 and beta > 0:
                        mb_adv = mb_adv + beta * flat_sadv[mb]

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    if cfg.clip_vloss:
                        v_unclipped = (new_val - flat_ret[mb]) ** 2
                        v_clipped = flat_val[mb] + torch.clamp(
                            new_val - flat_val[mb], -cfg.clip_coef, cfg.clip_coef)
                        v_clipped_loss = (v_clipped - flat_ret[mb]) ** 2
                        v_loss = 0.5 * torch.max(v_unclipped, v_clipped_loss).mean()
                    else:
                        v_loss = 0.5 * ((new_val - flat_ret[mb]) ** 2).mean()

                    ent = entropy.mean()
                    loss = pg_loss - current_ent_coef * ent + cfg.vf_coef * v_loss
                    if cfg.surv_coef > 0:
                        sv = agent.surv(z_mb if z_mb is not None else
                                        agent.encode(flat_obs[mb])).squeeze(-1).float()
                        sv_loss = 0.5 * ((sv - s_ret[mb]) ** 2).mean()
                        loss = loss + cfg.surv_vf * sv_loss

                    if update <= cfg.value_warmup_updates:
                        # Critic-only warmup (as in train_symbolic.py): fit V on
                        # a frozen encoder so the untrained critic after BC
                        # neither drags the shared features nor feeds the
                        # actor noise advantages.
                        with torch.no_grad():
                            z = (agent._critic_encode(flat_obs[mb])
                                 if agent.separate_critic
                                 else agent.encode(flat_obs[mb]))
                        v_loss = 0.5 * ((agent.critic(z).squeeze(-1).float()
                                         - flat_ret[mb]) ** 2).mean()
                        loss = cfg.vf_coef * v_loss
                    elif anchor_active and current_anchor > 0:
                        if teacher is not None:
                            # Live labels: the rollout already paired each
                            # state with the teacher's chosen action.
                            # Anchor on the same minibatch the PG loss uses,
                            # so we don't bias toward stale teacher states.
                            flat_teacher = teacher_buf.reshape(-1)
                            bc_logits = agent.actor(agent.encode(flat_obs[mb]))
                            anchor_ce = F.cross_entropy(
                                bc_logits.float(), flat_teacher[mb])
                        else:
                            bc_M = len(bc_data[3])
                            n_lab = (int(round(cfg.bc_batch_size * cfg.label_frac))
                                     if lab_y is not None else 0)
                            bc_idxs = anchor_rng.choice(
                                bc_M, size=min(cfg.bc_batch_size - n_lab, bc_M),
                                replace=False)
                            bc_obs, bc_acts, _ = _bc_minibatch(
                                bc_data[0], bc_data[1], None, bc_data[3],
                                bc_idxs, cfg, device)
                            if n_lab:
                                j = anchor_rng.integers(len(lab_y), size=n_lab)
                                bc_obs = torch.cat([bc_obs, torch.from_numpy(
                                    lab_obs[j]).to(device).float().mul_(1 / 255)])
                                bc_acts = torch.cat([bc_acts, torch.from_numpy(
                                    lab_y[j]).to(device)])
                            bc_logits = agent.actor(agent.encode(bc_obs))
                            anchor_ce = F.cross_entropy(bc_logits.float(), bc_acts)
                        loss = loss + current_anchor * anchor_ce

                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                optim.step()

                with torch.no_grad():
                    clipfracs.append(
                        ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
                    approx_kls.append(((ratio - 1) - (new_logp - flat_logp[mb])).mean().item())

        t_learn += time.monotonic() - t_phase   # the .item()s above synced

        # ---- Logging ----
        if update % cfg.log_every == 0:
            avg_ret = (sum(ep_returns) / len(ep_returns)) if ep_returns else float("nan")
            elapsed = time.monotonic() - t0
            sps = global_step / max(elapsed, 1e-6)
            lr_now = optim.param_groups[0]["lr"]
            anchor_tag = f"  anchor {current_anchor:.3f}" if anchor_active else ""
            print(f"{tag}upd {update:>4d}  step {global_step:>8d}  "
                  f"pg {pg_loss.item():+.3f}  v {v_loss.item():.3f}  "
                  f"ent {ent.item():.3f}  clip {np.mean(clipfracs):.3f}  "
                  f"avg_ret {avg_ret:.1f}  lr {lr_now:.2e}  "
                  f"entc {current_ent_coef:.3f}{anchor_tag}  sps {sps:.0f}  "
                  f"roll {t_roll / update:.2f}s learn {t_learn / update:.2f}s",
                  flush=True)
            print(f"     buf: ent_mean {ent_buf_mean:.2f}  ent_p10 {ent_buf_p10:.2f}  "
                  f"spread {spread_mean:5.2f}  top_a {top_act_idx}@{top_act_frac:.0%}",
                  flush=True)
            if cfg.surv_coef > 0:
                print(f"     surv: V {float(sval_buf.mean()):+.3f}  "
                      f"loss {sv_loss.item():.4f}  A_std {surv_adv_std:.4f}  "
                      f"deaths {int(-surv_rew_buf.sum())}  beta {beta:.2f}",
                      flush=True)
            if collapse_signals:
                print(f"     ** collapse-warning: {' | '.join(collapse_signals)}",
                      flush=True)

        if (cfg.save_best and len(game_scores) == game_scores.maxlen):
            score_mean = float(np.mean(game_scores))
            if score_mean > best_score_mean:
                best_score_mean = score_mean
                best = ckpt_dir / "ppo_digger_best.pt"
                torch.save({"agent": agent.state_dict(), "step": global_step,
                            "config": cfg.__dict__,
                            "best_score_mean": best_score_mean}, best)
                print(f"{tag}  new best rolling game-score mean "
                      f"{best_score_mean:.0f} -> saved {best}", flush=True)

        if cfg.save_every and update % cfg.save_every == 0:
            ckpt = ckpt_dir / f"ppo_digger_step{global_step:08d}.pt"
            torch.save({"agent": agent.state_dict(), "step": global_step,
                        "config": cfg.__dict__}, ckpt)
            print(f"{tag}  saved {ckpt}", flush=True)

    vec.close()
    final = ckpt_dir / "ppo_digger_final.pt"
    torch.save({"agent": agent.state_dict(), "step": global_step,
                "config": cfg.__dict__}, final)
    print(f"{tag}done. final checkpoint {final}", flush=True)


if __name__ == "__main__":
    main()
