# Digger RL: history

How the project reached the pipeline in [README.md](README.md): the
symbolic (RAM-state) agents that came first, the earlier pixel
attempts, and the lessons from each experiment, in order. Numbers in
older lessons were measured with the code of their day; every number
before Lesson 15 used the misaligned CV state.

## Symbolic agents (the earlier path)

**Symbolic observation** (`state_to_tensor`), 13 planes of 10x15 per
frame, 4 frames stacked into (52, 10, 15): dirt, emerald, digger,
monster, bag, cherry (not decoded yet), heading tile, facing (4
whole-board planes: R, U, L, D), fire ready (whole-board), bag moving.
Everything the teacher decides from is in it (Lesson 17).

**`SymbolicAgent`** (`train_symbolic.py`, ~1.3M params at 52 input
channels): 3x conv3x3 (32, 64, 64, ReLU, padding 1) -> flatten -> FC 128
-> linear actor (6 actions) and linear critic heads, sharing the trunk.
`--arch iter` is a weight-tied iterative variant (232k params, used in
the survival experiments).

The pixel `Agent` also has a NatureCNN encoder (`--arch nature`, the
default: conv 8x8/4, 4x4/2, 3x3/1 -> FC 512), used before Lesson 21.

### Symbolic training

1. **Behavioural cloning.** `collect.py` records (obs, teacher action);
   `train_symbolic.py --total-timesteps 0 --bc-traces ... --bc-val ...`
   fits cross-entropy and keeps the best held-out epoch. 5% noise
   injection (`--explore`) gives off-teacher states with the teacher's
   recovery labelled.
2. **DAgger.** `collect.py --student CKPT` lets the student drive while
   the teacher labels; retrain on the aggregate. Three rounds took
   held-out accuracy from 92.4% to 93.9% (86.6% on the steps where the
   teacher's action changes) and life length past the teacher's.
3. **PPO fine-tune.** `train_symbolic.py --load-agent CKPT`:
   critic-only warmup (`--value-warmup-updates`), a BC anchor to the
   teacher labels annealed 0.3 -> 0.05, score x 0.02 as reward,
   episodes ending at death onset, low lr / entropy, keep the best
   checkpoint.

### Symbolic scoreboard

Symbolic agents (2026-11-11), which read a 13-plane map decoded
from game RAM; 20 games each:

| Policy | Score | Life | L1 clean |
|---|---:|---:|---:|
| PPO fine-tune of `dagger3` (`ppo_ft1`, final) | 3662 ±161 | 331 | 16/20 |
| PPO fine-tune of `dagger3` (`ppo_ft1`, best) | 3752 ±196 | 330 | 11/20 |
| SmartHeuristic v6.4 teacher | 3269 ±241 | 290 | 13/20 |
| DAgger round 3 student (`dagger3`) | 2858 ±175 | 264 | 7/20 |

Earlier scoreboards (CV state, NatureCNN pixels, Dreamer, DQN) are in
the lessons below; every number before Lesson 15 used the misaligned CV
state.

## Lessons from PPO / DAGGER experiments

These are the substantive findings from ~10 distinct training runs. Each
took 30–90 minutes; collectively they map out what *actually* matters.

### 1. Pixel-from-scratch RL is hopeless without a teacher

Vanilla pixel PPO with NatureCNN + entropy bonus + shaping plateaued at
~50–75 score across multiple seeds and budgets (exp1, exp4_long_500k,
exp7_wide). The diagnostic signal is consistent: `pg loss ≈ 0`,
`clip_frac ≈ 0`, top action at 60–76% after collapse. PPO can't
extract a learning signal because (a) the encoder hasn't learned what
a digger / monster / emerald *is* yet, and (b) sparse-emerald rewards
average to noise over a random-action rollout.

### 2. Symbolic obs is a 3× improvement out of the box

Same trainer (`train_symbolic.py`), same recipe, only the
observation changed: pixel-PPO plateaued at 75, symbolic-PPO at 250.
The encoder no longer has to solve "where is everything"; it can spend
all its capacity on "what to do." But 250 is still a **local-optimum
basin** — both seed=1 and seed=2 land there. The diagnostic is the
same `pg ≈ 0, clip ≈ 0` pattern: policy doesn't visit "successful
exploration of level 2" states, so the gradient never points there.

### 3. Reward shaping alone doesn't escape the basin

Adding `--death-penalty 100` and `--time-penalty 0.01` to symbolic
PPO without any imitation did pull the policy out of NOOP-equivalent
attractors, but the run still landed in the 250–400 range. The basin
is *wide*, not just *deep*; small per-step gradients can't bridge it.

### 4. Bootstrap from a teacher is the single biggest lever

Adding **BC pretrain** (10 epochs of CE on 50k SmartHeuristic-driven
samples) **plus per-PPO-minibatch BC anchor** (0.5 → 0.05 anneal) took
symbolic PPO from 250 → 891 mean, with individual episodes hitting
1475 (teacher mean). BC pretrain hits 95.8% teacher-action accuracy
on the symbolic obs; PPO then refines, occasionally exceeding the
teacher's greedy heuristic.

### 5. PPO updates can *degrade* a BC-pretrained pixel policy

The same recipe on pixels collapsed: pixel PPO+warmup+anchor hit only
364, while a **pure BC pixel run with the same data hit 812**. The
diagnostic is clear: the BC pretrain reaches 88–92% teacher accuracy,
but during PPO updates the value-loss and PG noise pull the actor away
from teacher behavior and the score regresses. Death/time penalty,
which *helped* vanilla PPO escape its basin, *hurt* the BC policy.

  - **Pure-BC pixel** = 812 mean
  - **BC + PPO + anchor + penalty pixel** = 364 mean

Why the difference symbolic vs pixel: the symbolic encoder hits 95.8%
BC accuracy and the residual 4.2% errors are *closer* to teacher's own
greedy mistakes, so PPO refinement on top is net-positive. The pixel
encoder caps at 92% accuracy and the residual 8% are perception
errors compounding — PPO refinement can't fix those, and the noise
hurts.

### 6. Auxiliary symbolic-prediction head doesn't help pixel BC

Audit data: `dagger_pixel_aux` (BCE weight 1.0) got 583, `_aux_w03`
got 408, both worse than vanilla pixel DAGGER at 783. The hypothesis
("teach the encoder to recover the tile grid as an auxiliary task")
was tried twice; both weights hurt. The aux head reaches 99.9%
accuracy but the action-prediction features it competes with degrade.

### 7. Wider net hurts at this dataset scale

`dagger_pixel_w2` (NatureCNN width=2, 6.7M params) scored 483 vs
width=1's 783 on the same data. With ~30k aggregated samples that's
~5 samples per parameter; the FC layer memorizes iteration-0 mistakes
and overfits to states the student won't revisit. Wider would help
*if* we had 10× more samples or proper regularization (dropout, weight
decay, augmentation) — none of which the pixel trainer has.

### 8. The pixel BC ceiling is well below the symbolic one

Updated after a proper 50-episode re-eval. Pixel BC at 100k labels +
20 epochs reaches 92.1% teacher-action accuracy → **mean 629.5 score
(±32 sem)** across 50 episodes. The original 812 figure was a
10-episode artifact at the upper end of the ±100 SEM range.

Pure BC and DAGGER iterations on top (50k warmup + 3×25k
student-collected) land at indistinguishable means (629 vs 625, both
±~33 sem). The 8% per-step error rate from a 92% accurate policy
compounds badly over ~1000-step episodes; the teacher needs to be
~98% imitable for the agent to come close to teacher score.

The "pixel perception is the bottleneck" framing holds. The symbolic
BC ceiling (95.8% acc → mean ~890 score from symbolic + PPO) is real
representation headroom, not a fluke.

### 9. DAGGER iterations don't beat pure BC when the teacher is fallible

Standard DAGGER theory predicts iteration helps under covariate
shift. In our setting, with a *greedy* teacher (SmartHeuristic v5),
the teacher's labels on student-visited states are not reliably
better than its labels on its own trajectories — when the student
ends up in a corner the teacher would have avoided, the teacher's
greedy rule still picks reasonable but not necessarily recovery-
optimal actions. Result: 50k warmup + 3×25k DAGGER iters lands within
noise of plain 100k warmup + 20 epochs. Different mixing strategies
(e.g. disagreement-only sampling) could help; we haven't tried them.

### 10. MPS-vs-CPU is a non-issue

A single-seed PPO run on MPS underperformed CPU by 3×, suggesting a
framework bug. A 3-seed sweep showed MPS *winning* on the same
metric. A 50-trial Categorical-sampling probe found no statistically
significant bias on MPS. Conclusion: MPS's `multinomial` uses an
independent PRNG stream, so device-vs-device seed comparisons are not
meaningful, but within-device training is fine on either. The per-op
forward/backward math is bit-identical between MPS and CPU.

For pixel training (where CE on a NatureCNN dominates wall time), MPS
shaves ~40% off the warmup phase. For symbolic training (where DOSBox
is the bottleneck), MPS is a wash. **No reason to use `--force-cpu`
anymore unless reproducibility against a CPU baseline matters.**

### 11a. Teacher quality is the biggest lever (the snake lesson, confirmed)

SmartHeuristic v6 = v5 + three changes: (a) *phantom filter* — monster
detections on dirt tiles are CV artifacts (nobbins can't be inside
dirt) and are ignored, so no more fake dodges or wasted 50-step FIRE
cooldowns; (b) *under-bag transit rule* — dirt directly below an
intact bag may be dug through horizontally but never entered from
below (UP) and never lingered in (NOOP); (c) *Dijkstra emerald
routing* — moves are scored against a multi-source distance field
(dirt cost 2, bags block, under-bag dirt +6 surcharge) instead of
straight-line Manhattan.

The ablation grid (10 eps each) shows a strong interaction: neither
(b) nor (c) helps alone — each is actively harmful — but together
they double the teacher:

| Config | Mean |
|---|---:|
| phantom + transit + Dijkstra (**v6, shipped default**) | **1932** |
| v5 baseline (fresh re-bench) | 1010 |
| phantom only | 945 |
| phantom + transit + Manhattan | 832 |
| strict under-bag block (emeralds under bags unreachable) | 622 |
| Dijkstra only (routes into under-bag dirt) | 592 |

The router is what *exploits* the transit rule: it plans multi-tile
paths that dig under bags safely and detour around them; Manhattan
can't look far enough ahead to use the rule, and Dijkstra without the
rule plans paths that drop bags on the digger.

Downstream, the same BC recipe (identical net, 100k+3×25k budget,
92% train acc both times) went 629.5 → **1042** — the entire delta is
teacher score at constant imitability.

### 11b. DAGGER works once the teacher is worth imitating

With the v5 teacher, DAGGER iterations were within noise of pure BC
(Lesson 9). With v6, mid-evals climbed 755 → 965 → 1190 across three
iterations, and rollout teacher-agreement rose 59.5% → 64.3%. The
covariate-shift gap was always real; v5's labels on student-visited
states were just not good enough to close it.

### 11c. PPO on pixel BC: still net-negative, but the gap narrowed

PPO from the 1042 BC checkpoint with every anti-degradation lever we
now have — `--separate-critic` (value gradients can't touch the BC
encoder), `--bc-value` MC-return critic warmup + head rescale (no
initial value-loss shockwave), live v6 anchor annealed 0.3 → 0,
`--save-best` — evals at 851 ±44 (best ckpt) / 750 ±42 (final).
Training diagnostics were healthy the whole run (pg ≠ 0, clip
0.05–0.35, entropy 0.5–1.3, tiny value loss, rolling score rising
682 → 832), yet the stochastic-eval score is still ~3σ below BC.
Compare the old recipe's 812 → 364 (−55%): the levers cut the
degradation to −18% but didn't flip the sign. The pixel policy's 8%
per-step perception errors remain something PPO refinement cannot
fix — it can only trade teacher-shaped behaviour away against them.
`--save-best` earned its keep: final < best by 100 points.

### 12. DOSBox save-state is gameplay-valid but not byte-exact

Added libretro `retro_serialize` / `retro_unserialize` to the pybind
binding plus `DiggerEnv.save_state` / `load_state` on top. The visible
game (score, lives, digger position, monsters, dirt) round-trips
faithfully, so we can train from saved scenarios via `--resume-from`.
But two back-to-back restores + the same next action diverge after
~3 frames (1927 pixels differ) — DOSBox's internal timer / audio /
JIT state isn't fully serialized. So Go-Explore-style restart works;
deterministic policy A/B from a saved frame does not.

### 12b. Restore is input-live in gameplay states, dead inside the death sequence

Building the near-death curriculum turned up a sharp qualifier on the
above. Restoring an ordinary mid-play state and then pressing a key
works exactly as it should — controlled against a no-restore baseline
from the same position:

```
no-restore, LEFT (control)   [(1,4) ... (1,3), (1,3), (1,3)]
restore + LEFT               [(1,4) ... (1,3), (1,3), (1,3)]   matches control
restore + RIGHT              [(1,4), (1,5), (1,5) ... (1,6)]   diverges as it should
```

But a state captured a few agent steps before the `lives` counter
decrements is **frozen**: LEFT, RIGHT and NOOP produce identical
trajectories and the life is lost at exactly the same step. Those
states are inside Digger's death sequence — the outcome is already
sealed and input is ignored until the respawn.

The trap is that this is invisible from the `lives` counter. (It is *not* invisible in RAM: the death-stage word at `0x259E4` flips the moment the death starts; see 12c.) `lives` only
decrements when the sequence *finishes*, and the death animation still
renders a digger-coloured sprite, so `GameState.digger.present` stays
true throughout. Trying to measure the animation length by watching for
the sprite to vanish returns a median gap of **0** and tells you
nothing. Only replaying a restored state under different actions
exposes it.

Practical rule: **any curriculum built on save-states must validate
escapability by replaying under at least two different action
sequences.** A scenario set where every policy dies at an identical
fixed step is a set of corpses, not a set of hard problems — and it
looks exactly like a set of hard problems in every metric that doesn't
involve replaying it.

### 12c. ~~Save-states lose the digger's position across processes~~ — retracted: it was a stale framebuffer plus a late death anchor

An earlier version of this section claimed a `retro_serialize` blob
loaded into a freshly booted DOSBox brings the digger back at the spawn
point. **That was wrong.** Reading the game's own RAM settles it:

- **Game RAM round-trips byte-exactly across processes** (0 of 649,120
  bytes differ after `load_state` in a new process), and LEFT/RIGHT from a
  cross-process restore produce exactly the trajectories they produce
  in-process.
- **The framebuffer is not part of the state.** For ~3 emulator frames
  after `unserialize`, `get_frame()` still returns whatever the core last
  drew: the spawn screen in a fresh process (the "(9, 7)" in the old
  table), or the pre-restore screen in-process. `DiggerEnv.load_state`
  now runs 3 frames before returning, so the first observation after a
  restore matches the restored game.
- **The CV extractor sometimes reads a nobbin as the digger** (a frame
  with the digger visibly at (1, 4) parsed as (6, 10), where a nobbin
  was). Checking positions through CV made the confusion worse.
- **What actually sealed every scenario (12b) is the death anchor.**
  The digger's record lives right next to `lives` in RAM (`0x259C8` x,
  `0x259CA` y, `0x259CC` column, `0x259CE` row, `0x259E4` death stage:
  1 = alive). A death *starts* ~100 agent steps (~6 s) before `lives`
  goes down: bag or monster hit, death animation, then a 60-tick
  tombstone countdown, all with input ignored. Anchored on the lives
  decrement, lookbacks of 15/25/40/60 were all inside that window:
  **320 of 320** scenarios in `death_bcclone_far.pkl` load with the
  death stage already off "alive".

`DiggerEnv.step` now returns `digger_rc`, `digger_xy`, `death_stage` and
`dying` in `info`, read straight from RAM. `collect_death_states` anchors
on death onset. Re-collected that way (teacher driving, 12 deaths), the
scenarios respond to input, and escapability rises with lookback as a
real curriculum should:

| lookback before onset | teacher survives 50 steps | random survives |
|---:|---:|---:|
| 3 | 0/12 | 0/12 |
| 5 | 1/12 | 1/12 |
| 10 | 2/12 | 1/12 |
| 20 | **6/12** | 3/12 |

Same-process and cross-process save/restore both work, so a scenario
recorded by hand in `play.py --live` (S with `--save-slot`) is a
valid `--resume-from` start again.

### 12d. Deaths are now detected at onset, not at the lives decrement

`DiggerEnv` reports `death_event` on the frame the RAM death stage
leaves "alive". With `episodic_life` the episode ends there, the death
penalty lands on that step, and `reset()` plays the ~100 input-ignored
steps of the death sequence out before handing back the respawned
digger. A death onset on the last life sets `real_done` at once, since the
game's outcome is already sealed. Both frame-skip helpers OR the one-frame
flag across sub-frames. Without that, 3 deaths in 4 were dropped.
Measured with NOOP: an episodic life went from ~730 to ~350 emulator
frames, and the difference is all dead time.

**Life lengths before this change are inflated.** `evaluate.py`
used to measure from one lives drop to the next, which counts the
previous death sequence. Measured at onset, a random policy's life is
**~96 agent steps** (was 194). The "life length" column in the
survival-reward table below is in the old units: subtract ~100 for
comparison. The ordering is unaffected.

### 12e. PPO with the onset death marker (2026-10-04)

Three 400k-step PPO fine-tunes of the symbolic BC clone, same session,
all with onset-terminated episodes, score x 0.02 (emerald = +0.5),
shaping off, and a v6.4 teacher anchor annealed 0.3 -> 0.05. Near-death
scenarios were collected with the BC clone driving and anchored on death
onset: 320 for training (`onset_bc_train.pkl`) and 120 held out
(`onset_bc_heldout.pkl`, different run). Full games: `evaluate.py`,
30 games (teacher 20). Held-out: survive 60 steps from each scenario.

| Policy | Score | Life (steps) | L1 cleared without dying | L1 cleared | Held-out escapes |
|---|---:|---:|---:|---:|---:|
| Teacher v6.4 | 1304 +-132 | 161 +-11 | 1/20 | 6/20 | 29/120 |
| BC clone | 1229 +-115 | 167 +-10 | 0/30 | 9/30 | 24/120 |
| `onset_ctrl` (no death penalty) | **1341 +-76** | **188 +-11** | 0/30 | 13/30 | 25/120 |
| `onset_death` (-5 at onset) | 1293 +-75 | 187 +-9 | 0/30 | **16/30** | 31/120 |
| `onset_death_scen` (+50% scenario resets) | 943 +-86 | 178 +-10 | 0/30 | 5/30 | **32/120** |
| Random | - | ~96 | - | - | 17/120 |

- **PPO on the BC clone is no longer net-negative.** Both game-start arms
  beat BC by ~1 sem on score and ~1.5-2 sem on life length, and clear
  level 1 more often (13-16/30 vs 9/30). The earlier `bcppo_score` run
  tied BC. Onset-terminated episodes are the main change between the two,
  but one seed each is suggestive, not proof.
- **The -5 onset penalty did little.** Same score and life length as the
  control; held-out escapes 31 vs 25 out of 120 is inside binomial noise
  (+-~5).
- **Scenario resets teach escapes but cost the game.** `onset_death_scen`
  is best on the held-out set at long lookbacks (16/30 at 30 steps vs 9/30
  for BC), but its full-game score fell 30%. With half the episodes
  starting in a death trap with a penalty attached, the policy turns
  timid elsewhere. A lower `--resume-prob` (0.1-0.2) is the obvious next
  knob.
- **The goal metric didn't move: 0/120 clean level-1 clears across the
  ML policies.** Clearing level 1 takes several hundred agent steps on one
  life. The best policy averages 188. A +12% gain in life length doesn't
  close a ~3x gap.

### 13. Search teacher: the first policy that meets the goal (2026-10-04)

`tools/search_teacher.py` keeps SmartHeuristic as its default policy and
overrules it with in-process emulator rollouts. The rollouts are scored on
the RAM death flag (12d) and made possible by in-process save/restore (12c).
Per decision it plays the heuristic's action plus heuristic continuation
for `horizon` steps, `rollouts` times. If no rollout dies it takes the
heuristic's action; otherwise it rolls out all six actions and takes the
best (survival rate, steps survived, score gained). Same session, 7800
cycles:

| Policy | Games | Score | Life (steps) | L1 cleared without dying | L1 cleared | Cost/step |
|---|---:|---:|---:|---:|---:|---:|
| SmartHeuristic v6.4 | 20 | 1504 +-117 | 188 | 1/20 | 8/20 | <1 ms |
| **Search h=24, r=2** | 16 | **3844 +-450** | **670** | **5/16** | **13/16** | 0.42 s |
| Search h=40, r=3 | 12 | 3802 +-380 | 635 | 3/12 | 11/12 | 1.0 s |

- Life length goes up 3.5x and score 2.5x. The full search runs on ~28%
  of steps (40% for h=40) and overrules the heuristic on ~19%.
- Looking deeper didn't help: h=40/r=3 is within noise of h=24/r=2 at
  2.4x the cost. Most fatal mistakes are visible within ~24 steps (96
  frames), matching the near-death escapability curve.
- This was made affordable by two speedups: 7800 emulated cycles (0.55 vs
  3.4 ms/frame, same gameplay timing) and the vectorised CV extractor
  (3.8 vs ~10 ms/frame). Rollouts also run CV only when the heuristic
  decides.
- It is a teacher, not a deployable agent: 0.4 s per step and it reads
  RAM and calls the emulator. Next is distilling it, starting with
  symbolic BC/DAgger on its labels, then pixels.

    python evaluate.py search --episodes 2   # ~10 min/game

### 14. Imitating the search teacher: accuracy rises, survival doesn't (2026-10-04)

~100k search-teacher steps (`tools/gen_search_trace.py`, 14 parallel
collectors). Every decision is stored as 84x84 RGB, native-aspect 100x160
RGB, and the symbolic grid, so one set of labels trains every input type
(`tools/train_bc_traces.py`, 13 files train / 1 held out). 10-game
evals, same session:

| Student | Held-out acc | Score | Life (steps) |
|---|---:|---:|---:|
| symbolic + previous action | **64.7%** | 653 +-85 | 167 |
| symbolic | 55.8% | 598 +-82 | 165 |
| pixel 100x160 | 44.5% | 550 +-106 | 143 |
| pixel 84x84 | 42.0% | 398 +-75 | 159 |
| pixel 100x160 + previous action | 60.8% | 200 +-55 | 157 |
| (heuristic teacher / search teacher) | - | 1504 / 3844 | 188 / 670 |

- **Perception is not the main gap.** A student that reads the exact
  symbolic grid tops out at 56% held-out. Native-aspect pixels add only
  ~2.5 points over 84x84. Every student memorises: train accuracy keeps
  climbing to 75-86% while held-out peaks in epochs 2-5 and then falls.
- **The labels are self-consistent but persistent.** Asked twice on the
  same state the teacher agrees 95% (76% on searched steps), and
  `label[t] == label[t-1]` already scores 58.5%, better than every
  history-free student. Adding the previous action as input lifts
  symbolic to 64.7% and pixel to 60.8%. Stacking 4 steps of symbolic
  history adds nothing beyond that.
- **None of it moves life length.** Every student lives 143-167 steps,
  at or below the plain heuristic (188) and far from the teacher (670).
  The previous-action pixel student is the copycat failure: it learns
  "repeat the last action" and then repeats its own mistakes, scoring
  200.
- **Why:** the teacher's advantage lives in the ~20% of steps where
  lookahead overrules the heuristic. Those are the least predictable from
  the current frame, and BC's average-accuracy objective barely weights
  them. The students learn the persistent, heuristic-like 80% and miss
  the decisions that keep the digger alive.

Next: store the search's per-action survival estimates and searched
flags in the traces, then distil *those*: weight the overruled steps and
add a per-action danger head as a soft target. Then run DAgger so the
student gets labels in the states where it actually dies.

### 15. The CV symbolic state was wrong a third of the time; it now comes from RAM (2026-11-11)

Measured against the digger's RAM record over 3000 heuristic steps,
`extract_state_fast` put the digger on the right tile only 62.6% of the
time. It lost the sprite 7.5% of the time, was off by 2+ tiles 96 times,
and flickered A->B->A on a fixed RAM tile 25 times. The column error
climbs from 2% at col 7 to 50% at col 0 and 92% at col 14. The cause is
the tile grid: the game draws tile (h, v) at x = h*20+12, y = v*18+18 in
320x200, i.e. 40x36 px tiles from (24, 36) on our frame, while the CV
code assumes 42.67x36.8 px tiles from (0, 32).

`extract_state_ram` replaces it everywhere a symbolic state is consumed
(symbolic env, heuristic teacher, search rollouts, pixel-trainer teacher
labels). RAM layout, found by scanning for the level-1 layout and spawn
coordinates and checked against the sobomax struct definitions:

| Offset | What | Layout |
|---|---|---|
| `0x259C8` | digger | int16 x, y, h, v, rx, ry, mdir, dir, _, recharge, fire x, y, dir, _, deathstage ... lives (+0x2A), notfiring (+0x2E) |
| `0x25A3E` | emeralds | int8[150], nonzero = emerald |
| `0x25AD6` | monsters | 6 x 36 B: x, y, h, v, xr, yr, dir, hdir, t, hnt, death, bag, dtime, stime, chase, flag, nob, alive |
| `0x25D1A` | bags (live copy) | 7 x 26 B: x, y, h, v, xr, yr, dir, wt, gt (gold timer), fallh, wobbling, unfallen, exist |
| `0x2600C` | dirt field (live copy) | int16[150], bit 0x2000 set = not dug through |

Objects map to the nearest tile. The cherry is not decoded yet; channel 5
stays zero, as it always was under CV. The ~3-frame framebuffer lag
after a no-refresh restore (12c) no longer matters, because RAM is
current immediately.

The unchanged v6.4 heuristic, fed exact state (20 games, 2 seeds, same
session; the two seeds replay identical first four games):

| Teacher v6.4 on | Score | Life (steps) | L1 cleared | L1 cleared without dying |
|---|---:|---:|---:|---:|
| CV state (Lessons 12e, 13; earlier sessions) | 1304-1504 | 161-188 | 6-8/20 | 1/20 |
| **RAM state** | **2399** (2805 +-325 / 1993 +-197) | **246** (273 / 219) | **20/20** | **0/20** |

The teacher now clears level 1 every game, but still never without
losing a life. All earlier symbolic results (BC clones, PPO, search
traces) were trained on the noisy state and should be re-run.

### 16. The teacher paced back and forth; it now plans from the tile it is heading into (2026-11-11)

Watching `--live` showed the digger reversing over and over from about
step 55. It counted 38-42 reversals in the first 600 agent steps. There
were three causes, all in `SmartHeuristic`:

1. **Planning from the rounded tile.** The game only accepts a turn at a
   tile boundary (`digger.c` updatedigger: vertical needs rx == 0,
   horizontal needs ry == 0). A perpendicular key held mid-tile keeps the
   digger going and turns it at the boundary. The heuristic scored moves
   from the nearest tile, which flips as the sprite crosses a tile
   midpoint, so the plan flipped with it. It now plans from the tile the
   digger is moving into (`_heading_tile`, using the RAM x/y now on
   `DiggerPos`).
2. **An emerald the rules won't let it take.** The no-UP-into-under-bag
   rule blocked the move, but the emerald-distance field still counted the
   emerald one step away. Every legal move then tied and it paced beside
   it. The field now forbids that edge too.
3. **Turning back mid-tile on emerald distance.** Heading into an emerald
   tile, the emerald counts as eaten, so the field can prefer turning
   back. It then turns before eating it, and the emerald is a target
   again. A mid-tile reversal now has to win on safety (hazard / fall
   column / monster distance); it can't win on emerald distance alone.

Reversals dropped to 4-6 in 600 steps, and those are firing turns and
retreats. Same session, 20 games each, RAM state:

| Teacher v6.4 | Score | Life (steps) | L1 cleared | L1 cleared without dying |
|---|---:|---:|---:|---:|
| plan from rounded tile | 2124 (2233 / 2015) | 234 | 20/20 | 1/20 |
| **plan from heading tile** | **2783** (2945 / 2620) | **263** | 20/20 | **6/20** |

### 17. A BC student now plays about as well as the teacher (2026-11-11)

The first pure-imitation run on exact (RAM) state. Changes that made the
teacher fully imitable:

- **The observation carries everything the teacher decides from.**
  `state_to_tensor` grew from 6 to 13 planes: heading tile (what the
  teacher plans from, Lesson 16), facing (4 whole-board planes), fire
  ready (whole-board plane, from the game's recharge state), and bag
  moving. With 4-frame stacking the obs is (52, 10, 15).
- **No hidden teacher state for firing.** On RAM state `SmartHeuristic`
  gates FIRE on the game's own recharge (`DiggerPos.can_fire`) instead of
  its private 50-step countdown. Same session, 20 games: 3098 vs 2931
  score, 278 vs 269 life, 6/20 vs 9/20 clean L1 (within noise).
- **Noise injection when collecting.** `gen_symbolic_trace --explore
  0.05` plays a random action 5% of the time but always records the
  teacher's label. Students see off-teacher states with the recovery
  labelled. Parallel collectors also diverge this way; the emulator is
  deterministic.
- **Held-out BC accuracy.** `train_symbolic --bc-val` reports
  per-epoch held-out accuracy and accuracy on steps where the teacher's
  action changes, and keeps the best epoch.

8 collectors x 25k steps (~2 min). 175k train / 25k held out, default CNN,
20 epochs: train acc 99.2%, held-out 92.4%, held-out at action changes
80.5%. Full games, same session:

| Policy | Score | Life (steps) | L1 cleared | L1 cleared without dying |
|---|---:|---:|---:|---:|
| Teacher v6.4 (RAM, game recharge) | 3098 | 278 | 20/20 | 6/20 |
| **BC student, sampled** | **2765** (89%) | **259** | 20/20 | **8/20** |
| BC student, argmax | 2395 | 248 | 10/10 | 2/10 |

Argmax is deterministic, so both seeds replay the same 10 games. It
is worse than sampling, likely because a wrong argmax repeats in a
deterministic loop, while sampling breaks out. The 99% vs 92% gap says
more data (or DAgger on student states) is the next lever.

### 18. DAgger lifts the student to the teacher's level (2026-11-11)

Three DAgger rounds on top of `bc_v1`. Each round, 8 collectors x 25k
steps let the previous student drive (sampled, 5% random) while the
teacher labels every state (`collect.py --student`). A fresh model is
then trained on all traces so far for 15 epochs. Held out: the teacher's
`bc_v1_7` plus each round's student-driven trace 7.

| Student | Train samples | Held-out acc | Acc at action changes | Score | Life | L1 clean |
|---|---:|---:|---:|---:|---:|---:|
| `bc_v1` | 175k | 92.4% | 80.5% | 2765 | 259 | 8/20 |
| `dagger1` | 350k | 92.0% | 82.7% | 2798 | 257 | 4/10 |
| `dagger2` | 525k | 93.3% | 85.1% | 3280 | 312 | 5/10 |
| `dagger3` | 700k | 93.9% | 86.6% | 3115 | 314 | 6/10 |
| teacher (same day) | | | | 3098 | 278 | 6/20 |

DAgger rounds are 10 games, one seed, so score differences between
rounds are within noise. Life length is the clearest signal: about 13%
above the teacher from round 2 on. The gain sits on the hard steps
(accuracy at action changes +6 points), where the student previously
drifted off the teacher's state distribution.

### 19. PPO takes the DAgger student past the teacher (2026-11-11)

`ppo_ft1`: 2M frames of PPO from `dagger3` (~45 min at 450-880 frames/s).
10 critic-only warmup updates came first. Then a BC anchor on the
`dagger3_*` traces, annealed 0.3 -> 0.05; reward score x 0.02; episodes
ending at death onset; lr 1e-4; entropy 0.001 -> 0.0005; best checkpoint
by rolling score kept. Command in "How to run".

| Policy (same session, 20 games, 2 seeds) | Score | Life | L1 cleared | L1 clean |
|---|---:|---:|---:|---:|
| teacher | 3269 ±241 | 290 | 20/20 | 13/20 |
| `dagger3` (PPO's start) | 2858 ±175 | 264 | 20/20 | 7/20 |
| `ppo_ft1` best | 3752 ±196 | 330 | 20/20 | 11/20 |
| `ppo_ft1` final | 3662 ±161 | 331 | 20/20 | 16/20 |

- **+28-31% over its own start and +12-15% over the teacher on score;
  life +14% over the teacher.** The score gap to the teacher is ~1.5-2
  sem, so it is suggestive at n=20; life length and clean clears agree.
- The value warmup did its job: KL and clip fraction stayed 0 for the
  10 warmup updates. Afterwards entropy rose from ~0.01 to 0.1-0.6, and
  training per-life score climbed from ~1500 to ~2500-3800.
- `dagger3` evaluated at 2858 here vs 3115 in its own run (10 games,
  one seed): the usual session drift; only same-session rows compare.
- The final checkpoint is as good as the "best" one, so the rolling-score
  selection did not pick a better point here.

The pixel student (`train_pixel.py`, 100k teacher-driven + 3 x 25k
DAgger steps, 4 x 84x84 RGB) reached 96.5% training accuracy but plays
at half the teacher's level (1513, life 188, 0/10 clean). Its mid-evals
were still rising at round 3 (1090 -> 1105 -> 1530), and that trainer has
no held-out split yet.

### 20. Restores were broken; later levels now exist on disk; shooting is mostly wasted (2026-11-11)

**Save-state restores stalled the digger.** `DiggerEnv.load_state`
released the held key before `unserialize`, but the release reaches the
guest on the next `run()`, *after* the restore. The game saw the key go
up while the wrapper thought it was still held, so it never pressed it
again: after every restore the digger stood still until the action
changed. Everything restore-based (the search teacher, the old
near-death scenarios) ran on this. Now a restore starts with nothing
held and the next step presses its key fresh.

**Restores are also not timing-exact.** Each one moves the game's tick
phase ~1 frame forward. Restoring every step made the game visibly
faster and dropped the teacher from ~3000 to ~1200 a game. So lookahead
must not restore the *played* game: run probes in a second process
(only one core per process), loading `save_state()` blobs there.

**Later levels.** `gamedat.level` is at `LEVEL_OFFSET = 0x2599E`.
`DiggerEnv.poke_level` patches it inside a serialize blob (RAM is stored
uncompressed there). `tools/level_states.py` pokes N-1 shortly before
level 1 ends, so the game builds level N itself: layout, background,
monster count and speed. Levels 1-8 each have their own plan; 9 and 10
reuse 6 and 7 (`levplan`). `data/save/levels` holds 4 starts per level
1-10 plus mid-level states, 87 in all; `DiggerEnv(start_states=...,
start_prob=p)` and `train_pixel.py --start-states/--start-prob` start
episodes from them.

One life from each level start (`evaluate.py --levels`, 8 runs per level):

| Level | teacher clear / eaten | `ppo_ft1` final | pixel DAgger v1 |
|---|---|---|---|
| 1 | 2/8, 65% | **8/8, 100%** | 1/8, 69% |
| 2 | 0/8, 22% | 0/8, 56% | 0/8, 17% |
| 3 | 0/8, 25% | 0/8, 31% | 0/8, 26% |
| 4 | 0/8, 26% | 0/8, 19% | 0/8, 13% |
| 5-10 | 0/48, 21-36% | 0/48, 11-20% | 0/48, **0-2%** |

- Nobody clears a later level in one life. PPO's edge over the teacher
  is a level-1 specialisation: it is behind the teacher from level 4 on.
- The pixel student stops eating emeralds at level 5: unseen backgrounds
  break it completely, not gradually.

**Shooting**, measured with `tools/fire_oracle.py`: from each step where FIRE
would be accepted and a monster is out, play FIRE then NOOPs vs only
NOOPs for 10 steps in a probe process; "would kill" if FIRE kills more.

| 8 games | fire-ready steps | would kill | fired | fired & killed | missed kills |
|---|---:|---:|---:|---:|---:|
| teacher | 4390 | 21 (0.5%) | 137 | 9 (7%) | 12 |
| `ppo_ft1` final | 3297 | 31 (0.9%) | 91 | 11 (12%) | 20 |

- A killing shot exists ~once per 100-200 steps, and both policies waste
  88-93% of their shots. Each miss costs the recharge (`levof10()*3+60`
  frames after the bullet dies).
- The cause is the teacher's labels, not missing observations. The obs
  already has "fire ready", facing, dirt and monsters. The bullet
  (`digger.c updatefire`) moves 8 px/frame horizontally and 7 px/frame
  vertically, and stops at any non-black pixel: dirt edges of a part-dug
  tile, emeralds, bags. The teacher's tile-level line-of-sight check
  can't see that, BC copies it, and PPO's kill reward is too rare (and
  anchored to the teacher) to unlearn it.

### 21. Pixel students across all levels; restores made exact (2026-11-11)

**Multi-level pixel imitation.** `collect.py --pixels` records frame
traces with 75% of games started from `data/save/levels`. One life from
each level start (8 runs per level, emeralds eaten):

| Level | teacher | old pixel (L1 only, 84px) | 84px all levels | 128px BC | 128px + DAgger |
|---|---|---|---|---|---|
| 1 | 65% | 69% | 38% | 69% | **74%** |
| 2-4 | 22-26% | 13-26% | 8-23% | 20-42% | 21-46% |
| 5-10 | 21-36% | **0-2%** | 13-23% | 21-31% | 20-36% |

- Training on every level fixed the collapse on unseen backgrounds.
- **Resolution was the bottleneck**: 84x84 -> 128x128 took held-out
  accuracy 69.3% -> 78.8% (47% -> 61% where the action changes).
- **IMPALA encoder + random-shift augmentation** (`--arch impala
  --aug-shift 4`, 2.2M params vs 4.8M) reached 87.2% held-out, but played
  no better (1641 vs 1740 over 20 games; bag deaths 30% vs 15%): higher
  accuracy on teacher states does not fix the student's own states
  without DAgger or RL.

**Deaths.** A bag kill leaves the death stage at 1 (DGR_DEATH_BAG ==
alive), so deaths now key off `dob.alive` (word 24) and `deathbag` gives
the cause; `evaluate.py` reports bag vs monster deaths.

**Rescue traces did not help as imitation.** `tools/rescue.py` rolls back
10/15/20 steps before each student death and records a branch that
survives 20 steps (72% of 1200 deaths rescued). Fine-tuning on them,
oversampled x3, changed nothing (1699 vs 1740; bag deaths 9 vs 9): many
actions survive, so the labels say little about *why* the student died.

**PPO from near-death starts learned to hide.** `px128_ppo1`: 50% level
starts + 50% near-death starts, death penalty 100 (-2 scaled) vs +0.5
per emerald. By 1.6M frames lives were 13% longer but greedy score fell
2245 -> 1688 and level 1 clears 10/10 -> 3/10. Stopped; `px128_ppo2`
drops the penalty and uses 20% *rescuable* near-death starts only.

**Exact restores (lockstep core).** Stock DOSBox Pure ends `retro_run`
by starting the next frame on its emulation thread, so RAM reads, key
events and `serialize()` land at a host-timing-dependent point mid-frame.
That was the ~1-frame drift per restore and why repeated restores of one
state diverged (at a different step each run, worse under load).
`patches/dosbox-pure-lockstep.patch` finishes the frame before returning
when `DBP_LOCKSTEP` is set: restore-and-replay is byte-identical, and
restoring every step no longer changes the game. It is now the default
(`DIGGER_LOCKSTEP=0` opts out); emulator throughput drops ~20%.
Separate `reset()`s still differ: each boot reads the host clock.

### 22. Pixel PPO past the teacher; bag-kill starts help, extra memory does not yet (2026-11-13)

All runs start from the IMPALA BC student (`px128_impala1`) or from the
previous run, 4M frames each, 8 envs, reward = score x 0.02 unclipped,
episodic life, half the episodes from a start pool.

| Run | Change | Sampled | Greedy | Bag deaths | Bag kills/game |
|---|---|---:|---:|---:|---:|
| `px128_ppo2` | no death penalty; 20% *rescuable* near-death starts; BC anchor 0.3 -> 0 | 3103 | 4833 | 14/60 | - |
| `px128_ppo3` | + state archive (`--archive-every 50`, snapshot own play, perturb, boost pre-death snapshots) | 4133 | 5138 | 2/60 | 3.8 |
| `px128_ppo4` | `ppo3` + 4M more frames (control) | 3898 | 4128 | 2/60 | 3.5 |
| `px128_mem1` | `ppo3` + 8 frames at offsets 0,1,2,3,6,10,16,24 | 3438 | 3650 | 6/60 | 6.3 |
| **`px128_bag1`** | `ppo3` + 20% bag-kill starts | **4325** | **5323** | **0/60** | **7.4** |

- **The state archive removed bag deaths** (23% -> 3% of deaths). Its
  pre-death boost replays the moments before the agent's own deaths.
- **Shooting barely matters.** The fire oracle over 4 `ppo2` games: of
  2842 steps with the gun ready, a shot would have killed within 10 steps
  in 4. The bullet stops at the first dirt pixel.
- **More frames of history (`--frame-offsets`) learned bag kills (6.3 per
  game) but lost emeralds** on later levels (16-25% vs 25-47%). The new
  input channels start at zero (`_widen_first_conv`, identical play at
  step 0), and 4M frames were not enough to work them in.
- **Plain continuation (`ppo4`) did not help**: `ppo3` is a plateau for
  this recipe, not an under-trained run.
- **Bag-kill starts worked.** `tools/bag_kills.py` plays `ppo3`, and at
  each bag kill (a monster's `death` field set to 1, which only
  `squashmonster` does) probes the states 6/12/20 steps earlier with
  NOOPs: 271 kills that happen anyway are dropped, 179 states where the
  kill depends on the play are kept. As 20% of starts: bag kills doubled
  (3.8 -> 7.4 per game), no bag deaths in 60 lives, best score so far.
- Still open: **all 60 deaths are monsters**, and no later level is
  cleared in one life (best: 74% of level 2's emeralds).

### 23. A second expert-iteration round helps; hesitation starts do not (2026-11-15)

`px128_exit2` repeats README step 8 from `exit1`, with new search traces
(`search2_*`) plus two of the old ones as the anchor: **5580** ±184
sampled, 5778 greedy, 409 steps per life (exit1: 5240 / 5520 / 372).
Per level, in one life: L1 100% of emeralds, L2 73%, L3 72%, L4 26%.

`px128_hes1` adds `tools/hesitation.py` starts to that run: states where
the policy's entropy is >= 1.2 (238) or where it stays on <= 2 tiles for
20 steps without scoring (62), as 20% of starts. Final 5588 ±298
sampled, 6135 greedy: within noise of exit2, better on L5 and worse on
L3, L7, L8. Why it did little:

- **High entropy mostly marks ties**, two equally good routes, not
  mistakes. Deaths happen at low entropy, where the policy is sure and
  wrong.
- 20% of starts, of which most are from L2-3, is a small share of the
  signal, and route choices pay off seconds later.
- No control run, so a small effect could not be seen anyway.

A start state alone does not say what to do there; the search-labelled
version of the same idea is Lesson 28's stuck search.

### 24. The teacher waits out its own death (2026-11-15)

`GameState` now carries `dying` and `death_stage` (digdat.deathstage:
monster -> arc -> anim -> tombstone, or bag -> anim -> tombstone; the
dirge starts in anim). Input is ignored for those ~100 steps, so
`SmartHeuristic` returns NOOP while dying instead of labelling noise.
Without `--episodic-life` the last death now plays out until `lives`
reaches 0 instead of ending the game at onset. All traces from here on
(`lv_*`) use this teacher.

### 25. The 2M-weight FC layer memorises layouts; small heads generalise (2026-11-15)

The IMPALA encoder ends in a 16x16x32 map flattened into FC 256: 2.1M of
its 2.2M weights, one per position. `tools/bc_levels.py` tests what that
costs: BC on chosen levels, scored per level on held-out traces, every
run cut to the same 148k samples. Teacher traces: `lv_{0..9}` (30k
steps from each level's starts), validation `lv_val_{0,1}`. L4 and L8
have layouts no other level shares (`levplan`: L9-10 reuse L6-7's).

| Run | Head | Params | Trained on | Mean, trained levels | L4 | L8 |
|---|---|---:|---|---:|---:|---:|
| `early` | FC | 2.2M | L1-3 | 0.841 | 0.463* | 0.468* |
| `spread` | FC | 2.2M | all but L4, L8 | 0.830 | 0.606* | 0.648* |
| `spread_pool8` | extra maxpool to 8x8, FC | 625k | all but L4, L8 | 0.847 | 0.673* | 0.730* |
| `spread_coord` | coordinate planes, conv, global max+mean pool | 153k | all but L4, L8 | **0.868** | **0.749*** | **0.829*** |
| `all` | FC | 2.2M | all | 0.844 | 0.820 | 0.847 |

\* = never trained on. BC accuracy (agreement with the teacher).

- **More levels in the teacher data help a lot**: trained on L1-3 only,
  the student scores 0.45-0.55 everywhere else.
- **The smaller the head, the better it transfers**: `coord` gets 0.83
  on L8 without ever seeing it, close to `all`, which trained on it, and
  it is also best on the levels it did see.
- **Play agrees** (one life from each level start, 8 per level): mean
  emeralds eaten per life, teacher 33.6%, `spread` 25.1%, `pool8` 32.2%,
  `coord` 33.2%; on the unseen L4/L8, `coord` 35%/34% vs `spread`
  17%/20%.

### 26. RGB is worth keeping, but only just (2026-11-15)

Every level uses the same 8 colours: black, dark red, red, brown, dark
green, green, yellow, white. Standard luma maps dark green (emeralds),
red and brown to ~0.30. A linear gray fitted to the palette,
(0.1846, 0.7231, 0.0923), keeps all 8 apart (0, .09, .19, .28, .37,
.72, .91, 1); being linear, it commutes with the area downscale.
`bc_levels.py` `spread` with one channel per frame:

| Input | Mean, trained levels | L4* | L8* |
|---|---:|---:|---:|
| RGB (12 ch) | 0.830 | 0.606 | 0.648 |
| luma (4 ch) | 0.815 | 0.595 | 0.611 |
| palette gray (4 ch) | 0.834 | 0.602 | 0.619 |

Luma costs a little, as the merged colours predict; palette gray
matches RGB. Either saves 1,152 weights in the first conv, so RGB stays.
The head (Lesson 25) matters far more than the input format.

### 27. Rebuilt from scratch on the small heads: pool8 is the keeper (2026-11-16)

The same pipeline for each head: BC on `lv_{0..9}` (15 epochs), PPO
(4M frames; starts: levels 0.5, near-death 0.3, bag kills 0.2; teacher
anchor 0.3 -> 0), then expert-iteration rounds (search traces as the
anchor, 0.5 -> 0.1). The near-death and bag-kill pools from the old
network are reused.

| Run | Params | Frames | Sampled | Greedy | Life | L1 clean | Bag kills | Emeralds/level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exit2` (FC, Lesson 23) | 2.2M | 16M | 5580 | 5778 | 409 | 16/20 | 8.6 | 51.4% |
| `coord_bc` | 153k | 0 | 1929 | | 228 | 2/20 | 0.9 | |
| `coord_exit1` | 153k | 8M | 3605 | 4240 | 348 | 2/20 | 6.1 | 51.2% |
| `coord_exit2` | 153k | 12M | 3971 | 5572 | 351 | 3/20 | 7.6 | 52.4% |
| `pool8_bc` | 625k | 0 | 1634 | | 196 | 2/20 | 0.8 | |
| `pool8_ppo1` | 625k | 4M | 4531 | | 310 | 12/20 | 1.5 | |
| `pool8_exit1` | 625k | 8M | 5758 | 4773 | 349 | 12/20 | 3.0 | 51.8% |
| `pool8_exit2` | 625k | 12M | 5798 | 5638 | 368 | 14/20 | 3.7 | 50.6% |

Life is steps per life (sampled), L1 clean is level 1 cleared without
dying in 20 sampled games, emeralds/level the mean share eaten in one
life over the 10 levels.

- **All heads reach the same per-level skill** (~51% of a level's
  emeralds per life) with similar training. They differ in where.
- **`coord` loses level 1**: 65% of L1's emeralds against 100% for the
  FC network, and every game starts there, so its full-game score lags.
  It is far better on L4 and L7. Pooling the map to 128 numbers stops
  layout memorisation, including the useful kind: a clean route through
  level 1.
- **`pool8` keeps both**: a 4x4 grid of features is enough for the L1
  route (95%), and it transfers better than the FC network.
- **`coord` samples badly**: 3971 sampled vs 5572 greedy.

### 28. Stuck search fixes greedy loops; level-done and lives (2026-11-16)

`tools/policy_search.py --stuck 20` also searches when the digger has
been on <= 2 tiles for 20 steps without scoring. Every action is held 8
steps and ranked by (survived, score gained, new tiles). Holding for 3
steps, as the monster search does, changed almost nothing: the greedy
policy walked straight back into the loop. In the 80k steps for
`pool8_exit2`, 5,609 were stuck and 636 got a different label; that
round lifted greedy play from 4773 to 5638 and greedy L1 clean from 2/10
to 6/10, while sampled play, whose randomness already broke loops,
stayed put.

`DiggerEnv.level_done()` reads gamedat.levdone, the word after the level
counter: -1 from the moment the last emerald is eaten, ~57 steps before
the level counter moves on. `poke_lives(n)` sets 1-99 lives.
`evaluate.py --levels DIR --lives N` plays each level start until it is
cleared or N lives are gone. Level 5 with 10 lives, 8 attempts:

| Policy | Cleared | Lives lost per clear | Emeralds eaten |
|---|---:|---:|---:|
| teacher | 8/8 | 4.0 | 100% |
| `coord_exit2` | 7/8 | 4.1 | 100% |
| `pool8_exit1` | 7/8 | 5.4 | 100% |
| `exit2` (FC) | 1/8 | 3.0 | 92-99% |

`exit2` eats nearly everything and then dies ten times in a row with a
few emeralds left: layout memory from L1 pulling it the wrong way on a
mostly dug-out level 5. Nobody clears it cleanly; even the teacher loses
3-5 lives.

### 29. Where the training time goes, and a bag-kill round that needs its anchor (2026-11-17)

**Time.** One round was ~2.5 h: ~75 min of search traces (4 CPU
processes at 0.2-0.3 s/step, each search up to 7 rollouts of 30 steps)
and ~75 min of PPO. On a quiet machine a PPO update (4096 frames, 8
envs) is 1.9 s of rollout and 2.7 s of learning. Learning is real GPU
work: 16 minibatches of 1024 128x128 frames forward and backward. A
rollout step is ~20 ms, of which the 8 emulators take 8 ms; the rest is
two GPU round trips per step. New in `train_pixel.py`:

- `--amp`: bf16 autocast and channels_last in the update, 1.4x per
  minibatch in isolation, 2.7 -> 1.7 s per update in training.
- 16 envs x 64 steps (the same 1024-sample batches) spreads the
  per-step overhead: 894 -> ~1160 frames/s with `--amp`.
- `--overlap` (step half the envs while the policy acts on the other
  half) gained nothing, since the emulators are not what it waits on.
- Categorical argument validation is off (a device sync every step).
- The log line shows `roll`/`learn` seconds per update.

Search is CPU-bound and embarrassingly parallel, so more workers
(10 x 8k steps instead of 4 x 20k) is the cheap win there.

**Bag-kill round.** `pool8_exit2` makes 3.7 bag kills a game against
`exit2`'s 8.6, so `tools/bag_kills.py` was rerun on its play (267
starts in `data/save/bag_kills_p8`) and PPO trained from there as the
old `bag1` did: no anchor, 20% bag-kill starts. Two things changed at
once, so a two-run ablation followed:

| Run | Anchor | Settings | Sampled | Greedy | Life | L1 clean (s / g) | Bag kills (s / g) | Emeralds/level |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `pool8_exit2` (start) | | | 5798 | 5638 | 368 | 14/20 / 6/10 | 3.7 / 3.8 | 50.6% |
| `pool8_bag1` | none | amp, 16x64 | 4505 | 4908 | 312 | 10/20 / 6/10 | 2.2 / 2.9 | 44% |
| **`pool8_bagA`** | search traces 0.3 -> 0.1 | amp, 16x64 | **6476** | **6903** | **406** | **15/20** / 5/10 | 3.4 / 4.9 | **52.7%** |
| `pool8_bagB` | none | fp32, 8x128 | 5370 | 6768 | 344 | 9/20 / **10/10** | 3.2 / **7.3** | 40.8% |

- **`pool8_bagA` is the best pixel agent so far**, ahead of `exit2` by
  ~900 sampled and ~1100 greedy with a quarter of the weights.
- **Keep the anchor after expert iteration.** Without it the policy
  drifts (entropy rose to 0.6-0.8 mid-run): it sharpens its best line
  (B's greedy play clears L1 10/10 and makes 7.3 bag kills) but loses
  sampled score and the later levels (41% vs 53%).
- **Without the anchor, the old settings did much better than the new
  ones** (B vs `bag1`). A likely cause is the 64-step rollouts: GAE
  bootstraps from the critic twice as often, and bag kills pay seconds
  after the setup. With the anchor, the new settings are fine. One seed
  each.
- Bag kills are still the gap with `exit2`.

### 30. GRPO from emulator snapshots; search labels hurt; a time-scaled death penalty breaks the plateau (2026-11-18/19)

`train_grpo.py`: groups of G=8 rollouts from one exact emulator snapshot
(half of them 6-16 steps before the policy's own deaths), advantage =
(R - mean) / std within the group, PPO-clip loss plus a k3 KL to the
starting policy, CPU workers one weight version stale. Same-seed evals:
40 sampled games (seed 99) and 30 greedy (seed 5).

| Policy | Horizon / death penalty | Sampled | Greedy |
|---|---|---:|---:|
| `pool8_bagA` | (PPO) | 6008 | 6708 |
| `pool8_bag2` | 5th PPO round from bagA | 6894 | 6895 |
| `grpo1` it100 (published) | 32 / 10 | 7020 | 6969 |
| GRPO from bag2 it100 | 32 / 10 | 7114 | 6695 |
| `grpoLt` -> `grpoLt2` it200 | 128 / 10 + 15 x share of horizon not survived | **7274** | **7318** |

- **Short-horizon GRPO only removes sampling blunders.** v1 gained ~1000
  sampled and nothing greedy, peaked at it100 and then drifted (KL 0.02
  -> 0.56). Continuing it with a fresh reference, or GRPO from bag2,
  stayed at ~7000.
- **Branch groups (force each action for 3 steps) made shooting worse**:
  forced FIRE while reloading = standing still, which often beats
  walking into a monster.
- **Search labels as a CE loss collapse the policy**, in-loop (2506 by
  it25, 386 labels-only) and even mixed into the PPO anchor at 15%
  (4343). Per-state labels are only 64-77% self-consistent (two halves
  of 8 sampled continuations), and near monsters they spread almost
  evenly over all six actions, so the network learns "near a monster,
  act at random". FIRE spam (600+ presses while reloading) comes back
  every time. `tools/death_labels.py` and `train_pixel.py --label-sets`
  are kept for reference.
- **The policy can see whether it is loaded** (linear probe on the 256
  features: 98.9% vs 81% majority) yet fires 8x more while reloading:
  a learned habit, not missing information. No dead units; effective
  rank ~33 of 256: not at capacity.
- **A PPO round after GRPO undoes it** (5856 sampled from grpo1's 7020).
- **The death penalty must give a signal when every rollout dies.** With
  a flat penalty (25) at H=128 only 2-4 of 6 groups had any spread and
  nothing improved; scaling it by how early the death came (dying at
  once 25, at the end 10) used 4-6 of 6 and climbed steadily, and is
  the first change since bagA to move greedy play. It peaked at
  `grpoLt2` it200 (20 groups/iter); 300 more iterations (`grpoLt3`)
  gave 7316, 7058, 6996 on 20 games against Lt2 it200's 7624.
- Shooting is still the weak spot: Lt2 it200 passed up a loaded aimed
  shot before 19/60 deaths. A kill only pays if it lands inside the
  horizon, and a missed shot costs nothing.
- **`grpoLt2` it200 was published** on 100 sampled (seeds 99+7) / 70
  greedy (seeds 5+11) games: 7251 / 7121 against `grpo1`'s 6765 / 7388.
  Greedy means swing by ~700 between 30-40-game seed sets; judge on 70+.
- **Shot costs, 200 more iterations from Lt2 it200** (20 games seed 99
  unless noted):
  - `--miss-cost 1.0 --dud-cost 0.2`: duds 110 -> 18, but shots 33 -> 13
    and kills 6 -> 1: it stopped shooting. ~6900.
  - `--dud-cost 0.2` alone (FIRE while reloading, exact from RAM): duds
    110 -> 43, kills kept (7 from 20 shots). it200 read 8162 on 20
    games but 7013 sampled / 6880 greedy on the full 100 / 70: no gain.
  - `--bootstrap 1.0` (critic V(s_end) added to rollouts that survive
    the horizon): more groups with signal (9-10 of 12), cleaner shots
    (0 into dirt), score 6400-7200: no gain. The critic head has not
    been refit since GRPO changed the shared encoder.
- **Hard states 64-128 steps before deaths** (`--hard-back 64,128
  --hard-stride 4`, from Lt2): 16 of 20 groups with signal, but 40-game
  scores 6937 / 7350 / 7272 / 6683 against Lt2's 7274. No gain.
- **The critic was stale.** `tools/refit_critic.py` (ridge refit of the
  head alone on ~28k states of the policy's own play, discounted return
  to the next death): held-out R^2 0.05 -> 0.80, mean prediction 13.2
  -> 8.4 (actual 8.4). With the refit head, `--bootstrap 1.0`
  (`grpoV2`): 40-game scores 7487 / 6846 / 7479 / 7039; it50 on 100
  sampled / 70 greedy games 7308 / 7586, the best on both counts so
  far (Lt2 7251 / 7121, grpo1 6765 / 7388), though the greedy margin is
  only ~1.4 standard errors.
- Since Lt2 every GRPO variant rises to ~7300 sampled and drifts; the
  remaining deaths are mostly being caught 1-2 tiles from a monster
  with an escape 12 steps earlier (45/60).

### 31. The cherry is gated by kills, and the policy never makes them (2026-11-20)

grpoV2 ate the cherry 0 times in 30 games. The symbolic state never
decoded it, so the teacher behind BC never went for it. But the gate is
earlier: a life on a level spawns a quota of level + 5 monsters, at most
3 (level 1) or 4 on screen, and the cherry appears only once the whole
quota has spawned (monster.c), i.e. after quota - max-on-screen kills.
Ordinary kills use the quota up (the last one ends the level); monsters
eaten in bonus mode are added back. A new life resets the quota and
re-arms the cherry; emeralds and bags persist. Census of 40 grpoV2
games, per (life, level):

| | L1 | L2 | L3 |
|---|---|---|---|
| lives | 52 | 91 | 41 |
| kills needed for the cherry | 3 | 3 | 3-4 |
| kills made | ~0.6 | ~0.4 | ~1.4 |
| cherry appeared | 0 | 6 | 5 |
| intact gold bags left at clear | 5.9 | 3.5 | 2.0 |

The policy plays emerald-first: level 1 ends in ~300 steps with 3
monsters on screen, ~3 never spawned and ~6 bags unbroken.

RAM (found by writing the spawn counters with the new
`write_memory_region` and eating the cherry with a scripted walk):
`0x247C2` bonusvisible, `0x247C4` bonusmode, `0x25A3C` bonustimeleft
(229 at level 1, ~1 tick per agent step), `0x247E4..` nextmonster,
totalmonsters, maxmononscr, nextmontime, mongaptime, `0x247F0`
unbonusflag. `GameState` now carries cherry, bonus_mode, bonus_time,
cherry_pending and the quota.

GRPO harvest starts (`--cherry-prob`, `--poke-frac`, `--crowd-prob`):
cherry-up / bonus states, poked ones (spawn counters set so the cherry
appears next tick), and full-screen "crowd" states.
- H1 (no shaping): 1 cherry in 92 iterations. From poked states the
  cherry shows in every rollout but the policy never walks to it (0/56),
  so groups carry no signal. Stopped.
- H2 (+ `--cherry-shape 0.5 --bonus-shape 0.5`, potential-based, per
  tile): still 3 cherries in 200 iterations; from poked states it still
  stops ~6 tiles short (0/36 before and after). Kills per L1 life 0.5 ->
  0.67. Scores on 100 sampled / 70 greedy games: it100 7422 / 7457,
  it200 7432 / 7571 against grpoV2 7308 / 7586: no real change.
- So the cherry needs guided exploration (rollouts that actually reach
  it), not just a reward for it: GRPO cannot rank 8 rollouts that all
  miss.

### 32. Guided rollouts reach the cherry; imitation either does nothing or wrecks the policy (2026-11-20)

`tools/guide.py` adds scripted guides: Dijkstra on the tile grid from the
heading tile (dirt costs 2, bags impassable, monster neighbourhoods +8).
`cherry` walks to the cherry (chases monsters in bonus mode); `hunt`
fires when lined up, else walks to a firing line. Alone, from poked
states, the cherry guide eats the cherry 13-18/30 times (policy 0/30).
The hunt guide gets 0.4-0.6 kills per 64 steps from crowd states
(policy 0.2-0.5) but dies more and scores less. A "fire assist" (policy
plays, guide only presses FIRE when aimed) changes nothing: the policy
already fires when aimed; it just rarely gets aimed.

`train_grpo.py --guided k`: in cherry/poke/crowd groups the first k of
G rollouts follow the guide for U[--guide-min, --guide-max] steps, then
the policy; guided steps stay in the PPO loss with the policy's own
logp_old.
- G1 (`--guided 3`, 16..96 steps): guided rollouts ate 1192 cherries in
  200 iterations, unguided 50. The policy alone still 0/36. The guide's
  moves have pi ~ e^-12 under the policy (CE 11.8 at the start of G2):
  a clipped ratio cannot raise them meaningfully, and the KL pulls back.
  Scores flat (it200 7367 on 40 games).
- G2 (+ `--guide-labels`: the guide's moves up to the cherry, from guided
  rollouts that ate it, into the CE label buffer; `--ce-coef 0.3
  --kl-full 0.5`): CE 11.8 -> 0.45, accuracy 0.87; the policy alone ate
  6/36 at it25 and unguided cherries rose to 148 per 25 iterations.
  But the whole policy collapsed: life length 463 -> 189 (it25) / 252
  (it50), games of 500-5000 points. The cherry is a small sprite; "head
  to the top centre" leaked into ordinary states. Stopped at it~75.
- G3 (`--guide-label-last 16 --ce-coef 0.05 --kl-full 2.0`): no
  collapse, but no cherry either (0/36 alone at it200; unguided 33-66
  per 50 iterations). it150 on 100 sampled / 70 greedy games: 7351 /
  7167 against grpoV2 7308 / 7586. Not published.

Conclusion: even a policy that ate every cherry it saw would gain
little, because the cherry needs 3 kills per life and level-1 kills
stayed at 0.6-0.7 in every run. The lever is kills (bag drops and
lined-up shots), and a guide good enough to teach them does not exist
yet: the hunt guide is worse than the policy.

### 33. Back to the roots: PPO learns from a random network, GRPO does not (2026-11-21/23)

No teacher, no BC, no start states: fresh games, reward = 0.02 x score
(`--no-clip-reward`; `clip_reward` defaults to True and shows avg_ret
0), episodic life, `impala_pool8`, 8 envs, 20M frames each. Evaluated
on 40 sampled (seed 99) / 30 greedy (seed 5) games.

| Run | Change | Sampled | Greedy | Life (s / g) | L1 clean (s / g) | Bag deaths |
|---|---|---:|---:|---:|---:|---:|
| GRPO from random init | 128-step groups, no critic | ~200 at 6M, stopped | - | 140-190 | 0 | - |
| `px128_ppo_scratch1` -> `checkpoints/digger_px128_scratch_f4.pt` | 4 frames, gamma 0.99 | 4885 | 5499 | 267 / 289 | 8/40 / 14/30 | 13/120 |
| `px128_ppo_scratch_mem8` (published as `scratch_f8` until Lesson 35) | 8 frames at 0,1,2,3,6,10,16,24 | 5237 | 5341 | 291 / 321 | 11/40 / 7/30 | 16/120 |
| `px128_ppo_scratch_g995` | 4 frames, `--gamma 0.995` | 4175 | 4323 | 396 / 414 | 3/40 / 2/30 | 1/120 |
| grpoV2 (teacher pipeline) | - | 7308 | 7586 | 456 | - | - |

- **GRPO cannot start from nothing**: one scalar per 128-step rollout
  gives a random policy no per-step credit. It stays at random-policy
  level (124 points). It is a fine-tuner only.
- **PPO with a critic learns L1 alone**: 1498 at 6M frames (above the
  heuristic teacher's 1362), 4885 / 5499 at 20M, still rising (avg_ret
  ~35 at the end).
- **More history is not the bottleneck**: 8 frames buys a few percent,
  monster deaths unchanged (104/120 sampled).
- **Horizon is**: gamma 0.995 gives 45% longer lives and almost no bag
  deaths, but learns slower (799 at 6M) and stops finishing L1 (11/40
  sampled): it survives without taking the last, risky emeralds.
- Side probes on grpoV2 (`tools/rewind_traces.py`, `tools/self_imitate.py`):
  rewinding 16-256 steps on each death and re-sampling makes 19/20 games
  reach L3 deathless; L2 deaths need 64-256 step rewinds in 26/48 cases
  (route choices, not reflexes). CE on these deathless self-traces did
  nothing: the policy already picked 96% of their actions.

### 34. Paying only for survival does not make grpoV2 survive longer (2026-11-24)

`train_grpo.py --reward survive` (code in commit 9ebd73b, removed right after):
R = 0.1 per step alive + 5 per kill (from the RAM monster quota,
`monleft()`) - 10 for dying - 10 for eating the level's last emerald;
score ignored. From grpoV2, 300 iterations, 128-step rollouts, starts
on levels 1-2 only (`--max-level 2 --start-prob 0`), half of them 6-16
steps before the policy's own deaths.

| Checkpoint | Sampled (40) | Greedy (30) | Life | L1 clean s / g |
|---|---:|---:|---:|---:|
| grpoV2 | 7308 | 7586 | 456 | ~30/40 / 14/30 |
| survive1 it100 | 7132 | - | 447 | 29/40 / - |
| survive1 final | 6879 | 6988 | 453 / 441 | 28/40 / 20/30 |

- Lives did not get longer; monster deaths stay ~92%. Only greedy
  clean L1 rose (14 -> 20 of 30, ~2 standard errors).
- It did not learn to stay on the level: ~26 rollouts per iteration
  still ate the last emerald. Kills stayed at 0.1-0.2 per rollout.
- Same reason as before: groups from 6-16 steps before a death mostly
  all die, the others mostly all survive 128 steps. The deaths that
  matter are decided 64-256 steps earlier (rewind probe, Lesson 33), out
  of reach of a 128-step window whatever the reward.

### 35. Teacher-free PPO on fresh level starts gets within 5% of grpoV2 (2026-11-24/30)

From `px128_ppo_scratch_mem8` (Lesson 33), PPO continues with some lives
started at `data/save/levels_fresh`: the 40 fresh level starts (4 per
level, 1-10) of `data/save/levels`, without its mid-level states, which
an old teacher played. Same score reward, gamma 0.99, 8 frames.

| Run | Change | Sampled | Greedy | Life (s / g) |
|---|---|---:|---:|---:|
| `px128_ppo_scratch_mem8` | (start) | 5237 | 5341 | 291 / 321 |
| `px128_scratch_f8_lv` | +20M, start-prob 0.5, lr 1.5e-4, ent 0.005 | 4946 | 5235 | 295 / 305 |
| **`px128_scratch_f8_lv2`** -> `checkpoints/digger_px128_scratch_f8.pt` | +20M, start-prob 0.3, ent 0.003 -> 0.002 | **6872 ±168** | **7245 ±173** | 340 / 355 |
| grpoV2 | teacher pipeline + 3 GRPO rounds | 7308 | 7586 | 456 |

(lv / mem8 on 40 sampled / 30 greedy games; lv2 on 100 / 70, seeds 99+7
and 5+11. On the same 40 sampled games lv2 7123, grpoV2 7097; on the
same 30 greedy games 6793 vs 7781.)

One life from each fresh level start, share of emeralds eaten:

| Level | mem8 | lv | lv2 | grpoV2 |
|---|---:|---:|---:|---:|
| 1 | 90% | 70% | 82% | 93% |
| 2 | 25% | 42% | 48% | 77% |
| 3-10 | 4-22% | 25-39% | 29-40% | 41-61% |

- **Level starts teach later levels without a teacher**: points per
  life on levels 2-10 went up 3-8x in the first round.
- The first round (half the lives on level starts, entropy rising to
  ~0.9) cost level 1; the second (30%, lower entropy) got it back.
- **It trades lives for points**: ~2x grpoV2's points per life on level
  1 (3387 vs 1696, gold and kills), 100 steps shorter lives, 2/80 one-
  life level-1 clears vs 65/80. With episodic life and no death penalty
  a death only costs the discounted future (gamma 0.99), less than a
  nearby bag of gold.

### 36. Neither GRPO near-death starts nor a PPO death penalty lengthen scratch_f8's lives (2026-12-01/02)

Same 40 sampled (seed 99) / 30 greedy (seed 5) games:

| Run | Sampled | Greedy | Life (s / g) |
|---|---:|---:|---:|
| `scratch_f8` (start) | 7123 | 6793 | 349 / 334 |
| `px128_scratch_grpo1` it100 (grpoV2 recipe: hard 6-16, death 10 + 15 x time, bootstrap 1.0 from its own PPO critic, fresh level starts) | 6624 | 7268 | 336 / 356 |
| same, it200 | 6693 | 7064 | 342 / 348 |
| `px128_scratch_dp1` 5M (PPO, `--death-penalty 250`, i.e. -5 per death) | 4351 | - | 271 / - |
| same, 10M | 5908 | 6323 | 343 / 349 |

- GRPO: 19/20 groups carry signal (more than grpoV2, the policy is less
  sure), the score moves within noise, lives do not change.
- Death penalty: no hiding (unlike `px128_ppo1`), but the critic,
  trained without it, now misses every death by -5; the resulting large
  advantages first wreck the policy (lives *shorter*, 18/40 L1 fails),
  then it recovers to below the start. Lives end where they began.
- Together with Lessons 33-34: changing the price of death does not
  help; only a longer horizon (gamma 0.995) did. The fatal choices come
  64-256 steps before the death, and none of these methods compares
  alternatives that far back.

### 37. Vine branches (replays from pre-death states) do not lengthen lives either (2026-12-02/03)

`tools/vine.py` (code in 2340c50, removed after): 4 CPU workers
play the current policy. At each death one restores the snapshot 64-256
steps earlier and plays 6 sampled continuations of up to 256 steps,
each worth its undiscounted points plus V(s_H) if still alive. The
first 24 steps of every branch get a clipped PG term with advantage
(R - mean) / (std + 1), alongside ordinary PPO
(`px128_scratch_vine1`, 10M frames from `scratch_f8`, fresh level
starts 0.3). Same games as Lesson 36:

| Run | Sampled | Greedy | Life (s / g) | L1 clean (s / g) |
|---|---:|---:|---:|---:|
| `scratch_f8` (start) | 7123 | 6793 | 349 / 334 | 2 / 0 |
| vine1 5M | 5307 | - | 307 / - | 2 / - |
| vine1 10M | 6516 | 7073 | 322 / 350 | 2 / 4 |

- With gamma 0.99 the branch returns barely differ (std 1.5); undiscounted
  they do (std ~6), but only ~15% of branches live the full 256 steps.
- Workers deliver 1-3 groups per update: ~300 branch samples against
  PPO's 4096, too little to steer the policy. Score within noise, lives
  unchanged.

### 38. A survival bonus that grows with time alive halves the score (2026-12-03)

`--alive-max` (code in 2bd9404, removed after): k steps into a life
each step pays min(10, max(0, (k - 50) // 100 + 1)) raw points on top
of the score, so a long life is worth a growing stream that a death
cuts off (`px128_scratch_alive1`, otherwise as `vine1`). Same games:

| Run | Sampled | Greedy | Life (s / g) | L1 done (s / g) |
|---|---:|---:|---:|---:|
| `scratch_f8` (start) | 7123 | 6793 | 349 / 334 | - |
| alive1 5M | 2681 | - | 230 / - | 1/40 / - |
| alive1 10M | 3501 | 3849 | 281 / 305 | 1/40 / 3/30 |

- Lives got *shorter* in training (226 -> 187 steps by 2-3M), then
  slowly recovered to 258; the policy all but stopped clearing level 1.
- The counter is invisible: 8 frames span 24 steps, so the same screen
  pays 0 or 10 per step. To the critic the bonus is noise of the size of
  the score itself; it drowns the scoring signal and says nothing about
  how to survive.
- With Lessons 34-37: the reward is not the lever. At gamma 0.99 the
  critic sees ~100 steps, a third of a life (~345 steps, ~2300 points),
  so a death costs a third of what it should, whatever is added.

### 39. The policy sees its deaths coming; a survival critic still does not lengthen lives (2026-12-09)

**Death probe** (`tools/death_probe.py`): 48 sampled `scratch_f8`
games, 39.6k steps, each labelled with the steps left until that
life's death. ROC AUC on 9 held-out games:

| Model | <= 16 | <= 64 | <= 256 |
|---|---:|---:|---:|
| -V (the score critic) | 0.82 | 0.81 | 0.67 |
| linear on the frozen policy features | 0.86 | 0.86 | 0.83 |
| policy encoder fine-tuned | 0.91 | 0.87 | 0.84 |
| same net from random init, 8 frames | 0.84 | 0.87 | 0.80 |
| same net from random init, newest frame only | 0.85 | 0.84 | 0.78 |

(base rates 6% / 23% / 74%; the CNNs overfit after 1-2 epochs, best
epoch shown.) The danger is already in the policy's features (linear ~
fine-tuned), one frame predicts it as well as eight (an inner state is
unlikely to help), and nothing exceeds ~0.9 (spawns are not on screen).
The score critic ignores the far end: gamma 0.99.

**Survival critic** (`--surv-coef`): a second head on the shared
encoder, reward -1 per death, gamma 0.998 (~500 steps, more than a
life); the policy follows A_score/std + 0.5 A_surv/std (each normalised
on its own, survival term off for the first 30 updates).
`px128_scratch_surv1`, otherwise as `vine1`:

| Run | Sampled | Greedy | Life (s / g) | L1 clean (s / g) |
|---|---:|---:|---:|---:|
| `scratch_f8` (start) | 7123 | 6793 | 349 / 334 | 2 / 0 |
| surv1 5M | 5588 | - | 306 / - | 0 / - |
| surv1 10M | 6161 | 6142 | 351 / 345 | 6 / 4 |

- The head fits (V ~ -0.7, loss 5e-4) and the policy does not collapse,
  but lives end where they began and the score is lower.
- Control, `px128_scratch_ctrl1` (plain PPO, same settings, nothing
  added): 5195 / life 288 at 5M; 6242 sampled / 6977 greedy, life
  316 / 353, L1 clean 2 / 2 at 10M. Re-tuning the settled policy alone
  costs ~900 sampled points and dips at 5M. Against it, vine1, surv1
  and the death penalty (Lesson 36) are all within noise; only the
  survival bonus (Lesson 38) is truly worse. Continuing `scratch_f8`
  for 10M cannot show an effect this small.
- From random init (`px128_ppo_scratch_surv`, the `mem8` recipe of
  Lesson 33 + `--surv-coef 0.5`, 20M): 1812 sampled / 1423 greedy,
  life 292 / 296, L1 cleared 2/40 / 0/30. `mem8`: 5237 / 5341, life
  291 / 321, L1 38/40 / 30/30. Same life length, a third of the score:
  `mem8` learned to clear level 1 at 16-20M, the survival run never
  did. The survival term buys caution, not skill; it trades against
  the risky last emeralds instead of teaching how to dodge.

### 40. Expert iteration with short policy rollouts copies noise (2026-12-11)

`tools/expert_iter.py`, teacher-free: at states 16/48/96 steps before
each of the policy's deaths and at 1 in 6 random states, each of the 6
actions is held 4 steps, then the sampled policy plays 64 more, 4 times
(common random numbers across actions). Q = 0.02 x points, -46 (2300
points, a whole life) if it died, + V(s_H) if alive. Target pi(a) x
exp((Q - max Q) / 10); distill KL(target || pi) on this and the last
round's labels (3 epochs, lr 3e-5). 4 rounds from `scratch_f8`, ~4200
labels per 75-minute round on 12 CPU workers.

| Policy | Sampled (s99) | Life | Greedy s5 / s11 | Life s5 / s11 |
|---|---:|---:|---:|---:|
| `scratch_f8` | 7123 | 349 | 6793 / 7584 | 334 / 372 |
| round 1 | 6684 | 342 | 6871 / 6643 | 335 / 342 |
| round 2 | 6241 | 336 | - | - |
| round 3 | 6137 | 334 | - | - |
| round 4 | 5685 | 305 | 7239 / 6836 | 380 / 349 |

- The search barely beats the policy: mass on actions whose rollouts
  died, 0.23 -> 0.20 at random states, 0.55 -> 0.49 before deaths, and
  with 4 rollouts the gap between actions (~0.35) is about the noise.
- Distilling that is distilling noise: sampled play falls each round,
  and the policy's own mass on dying actions rises (0.230 -> 0.248).
  The greedy 380-step lives on seed 5 do not repeat on seed 11.
- The search *is* a better player (`expert_iter play`, fresh games,
  search every 8 steps, its mode held 4 steps, policy in between):
  12 games 6729 +- 500, life **424 +- 25**, level 1.8; the policy alone
  in the same harness, 36 games: 6397 +- 286, life 324 +- 10. +31%
  life at the same score, overriding the policy's argmax in only 10% of
  decisions (194/1910). The operator works; the distillation lost it:
  the soft target moves ~3% of probability mass, sampling washes that
  out, and the labels came from states the policy visits, not the ones
  the search player reaches.

### 41. Searching only where the death probe sees danger plays better than searching everywhere (2026-12-13)

The linear death probe of Lesson 39 (`death_probe fit --linear-out`,
`data/probe/f8_linear.pt`) gates the search player: `expert_iter play
--every 4 --danger ... --danger-thr T` searches every 4 steps, but only
where p(die within 64 steps) > T. 24 fresh games each:

| Player | Score | Life | Level | Searches / game | Overrides |
|---|---:|---:|---:|---:|---:|
| policy alone (36 games) | 6397 +- 286 | 324 +- 10 | 1.8 | 0 | - |
| search every 8 steps (12 games) | 6729 +- 500 | 424 +- 25 | 1.8 | 159 | 10% |
| **gated, T 0.4 (~top 25% of states)** | **7972 +- 315** | **453 +- 15** | 2.0 | 123 | 18% |
| gated, T 0.68 (~top 10%) | 6484 +- 352 | 346 +- 19 | 1.8 | 41 | 25% |

- At T 0.4: +40% life *and* +25% score over the policy alone, with
  fewer searches than searching every 8 steps. Dense search in danger
  beats sparse search everywhere; safe states gain nothing from it.
- At T 0.68 it searches too late: most of the gain is gone. The
  choices that matter come before the probe is sure.

### 42. Distilling the gated search player's overrides does not transfer either (2026-12-13)

`expert_iter play --record`: 48 games of the T 0.4 player (seed 3:
7780 +- 204, life 454 +- 11, so Lesson 41 repeats), keeping every
searched state with its chosen action plus 1 in 32 other states:
7675 states, 5814 searched, 1013 overrides. `distill --hard`: CE on
the overrides + KL(pi_old || pi) on all states, 3 epochs from
`scratch_f8`. Same 40 sampled games (seed 99):

| Policy | Sampled | Life | Overrides now argmax (train) |
|---|---:|---:|---:|
| `scratch_f8` | 7123 | 349 | 0 |
| hard, lr 3e-5 | 6606 +- 267 | 341 | 0.17 |
| hard, lr 1e-4 | 6379 +- 278 | 334 | 0.31 |

- The search player's lead (+130 steps, +1500 points) does not survive
  distillation. The network fits few of the 1013 overrides (CE ~1.4
  on 6 actions), and the more it fits, the worse it plays: the
  overrides look like pixel-level noise unless the search is there to
  hold the choice for 4 steps and re-check it 4 steps later.
- ~1000 overrides per 2 hours of 12 CPU workers is far from the
  millions of steps PPO learns from. Search is a test-time player
  here, not yet a teacher.

### 43. The search's action values are not predictable from the policy's features (2026-12-16)

`play --record` now keeps Q and the death rate of every searched
state. 72 more games of the T 0.4 player (seed 4): 8193 +- 140, life
488 +- 12 (third repeat of Lesson 41), 9677 searched states, 1759
overrides. `expert_iter fitq`: an MLP (256 hidden) on the frozen
policy features fits A = Q - mean_a Q, 14 files held out (1776
states, 354 overrides):

| Epoch | R2 | Per-state corr | Picks search's action | On overrides |
|---:|---:|---:|---:|---:|
| 0 | -0.02 | -0.01 | 0.799 (policy argmax 0.801) | 0.008 |
| 10 (best) | 0.04 | 0.09 | 0.788 | 0.062 |
| 50 | -0.08 | 0.07 | 0.768 | 0.093 |

Played in place of the search (`play --qhead`, same gate, its mode
held 4 steps; 36 games, seed 5): 7090 +- 246, life 358 +- 11, against
the policy's 6397 / 324 and the search's 7972-8193 / 453-488. The
small gain is what holding a near-argmax action for 4 steps in danger
buys, not the head (it agrees with the policy 98% of the time).

- With Lessons 40 and 42, three ways of moving the search into the
  network (soft KL, hard CE on overrides, value regression) all fail,
  and here the reason is visible: what makes one action better than
  another in the search is not in the policy's features.
- Likely reason: the emulator is deterministic and the snapshot holds
  the game's RNG, so the rollouts see the *actual* future (where
  monsters turn, when the next one spawns), which the screen does not
  show. The death probe tops out at ~0.9 AUC for the same reason. The
  search's edge is partly clairvoyance, which no policy can learn.
  Test: rerun the search player with the RNG reseeded in each rollout;
  whatever gain survives is the learnable part.

### 44. Most of the search's edge is lookahead, not foresight of the RNG (2026-12-17)

The game's random state is `dgstate.randv` at `0x2599A` (uint32 LE;
649 of 652 changes over 3000 frames follow main.c's LCG
randv * 0x15a4e35 + 1). `DiggerEnv.poke_rng` writes it with
`write_memory_region`; a restored snapshot replays byte-identically,
a reseeded one diverges (and is itself deterministic).
`expert_iter play --reseed` gives every search rollout a fresh RNG,
drawn from the rollout's seed so common across actions: the search
then samples futures instead of replaying the real one. Same gate and
seed as Lesson 41:

| Player | Games | Score | Life |
|---|---:|---:|---:|
| policy alone | 36 | 6397 +- 286 | 324 +- 10 |
| gated search, real future (Lessons 41-43) | 24 / 48 / 72 | 7972 / 7780 / 8193 | 453 / 454 / 488 |
| **gated search, reseeded** | 30 | **7451 +- 291** | **406 +- 18** |

- About 60% of the gain survives (+82 of ~+140 steps, +1050 of ~+1600
  points): most of the edge is lookahead over plausible futures, which
  a policy could in principle learn; ~40% was knowing the real one.
- So Lessons 42-43 did not fail only because the target was
  clairvoyant. The labels mix the two, and ~10k states of it is far
  too little for a pixel network to pick out the learnable part.

Timing, for reference: the game updates every 4-5 emulator frames
(~15 Hz at 70 fps), so one agent step (4 frames) is ~0.85 of a tick.

### 45. Frame skip 8 does not buy a longer horizon; it loses level 1 (2026-12-18)

The scratch1 recipe of Lesson 33 (f4, random init, 20M emulator
frames, gamma 0.99) at `--frame-skip 8`: one decision per ~1.7 game
ticks, so gamma 0.99 spans twice the game time
(`px128_ppo_scratch_skip8`). Same games, `evaluate.py --frame-skip 8`:

| Run | Sampled | Greedy | Life, steps (s / g) | Life, frames (s / g) | L1 done s / g |
|---|---:|---:|---:|---:|---:|
| scratch1, skip 4 (10M) | 3021 (20 games) | - | 260 | 1040 | 19/20 |
| skip 8 (10.6M) | 1934 | - | 108 | 864 | 0/40 |
| scratch1, skip 4 (20M) | 4885 | 5499 | 267 / 289 | 1068 / 1155 | 37/40 / 30/30 |
| skip 8 (20M) | 2515 | 2631 | 124 / 129 | 989 / 1034 | 4/40 / 2/30 |

- Training returns matched until ~5.5M frames; then scratch1 learned to
  finish level 1 (avg_ret 8 -> 22) and skip 8 did not (12 -> 16).
- Lives are *shorter* in game time, not longer: a doubled horizon in
  steps did not make the agent value life, and coarser control (turns
  only take on the tile grid) costs both dodging and the precise
  routes to the last emeralds. Half the decisions per frame also means
  half the PPO samples per frame.
- On f4 vs f8 (asked): no evidence either is better. Lesson 33's single
  runs split (sampled f8 +350, greedy f4 +160, both within noise) and
  the death probe (Lesson 39) predicts as well from one frame as from
  eight. scratch_f8 became the base only by its sampled score.

### 46. Gamma 0.995 on the teacher-free base keeps level 1 but does not lengthen lives (2026-12-19)

`scratch_f8` fine-tuned 10M frames with `--gamma 0.995` (30 critic-only
updates first), 30% fresh level starts, lr 1.5e-4, ent 0.003 -> 0.002
(`px128_scratch_g995ft`, `logs/run_scratch_g995ft.sh`). Same games:

| Policy | Sampled | Greedy | Life (s / g) | L1 done s / g |
|---|---:|---:|---:|---:|
| `scratch_f8` (re-evaluated, same day) | 6516 +- 224 | 7298 +- 243 | 321 / 346 | 34/40 / 27/30 |
| g995ft 10M | 6708 +- 270 | 6592 +- 288 | 349 / 340 | 28/40 / 25/30 |

- Level starts did their job: level 1 is still finished (the from-scratch
  g995 of Lesson 33 finished it 3/40).
- The +45% lives of Lesson 33 did not come: +9% sampled, -2% greedy,
  both within noise. That gain was the horizon trading score for life
  in a policy still learning; on a converged policy the critic's longer
  view changes little.
- `scratch_f8` re-evaluated on the same seeds gave 6516 / 7298, not the
  7123 / 6793 of Lesson 35: CPU evaluation is not bit-reproducible, so
  every comparison here re-runs the base in the same batch.

### 47. Soft distillation of the search, reseeded or not, changes nothing (2026-12-19)

The gated search player (T 0.4) with the game RNG reseeded in every
rollout, recorded over 120 games (`logs/run_exit3.sh`): 7347 +- 130,
life 385 +- 6 (Lesson 44: 7451 / 406), 1689 overrides in 9922 searches,
14012 states. `distill` (now reads `play --record` dirs) with a soft
target: KL to pi x exp(Q / tau) where the search ran, KL to pi at the
anchor states; 3 epochs, lr 3e-5. Control: the same on the 72
non-reseeded games of Lesson 43 (12596 states).

| Policy | Sampled | Greedy | Life (s / g) | L1 done s / g |
|---|---:|---:|---:|---:|
| `scratch_f8` | 6516 +- 224 | 7298 +- 243 | 321 / 346 | 34/40 / 27/30 |
| soft, reseeded search | 6299 +- 262 | 7217 +- 283 | 331 / 359 | 32/40 / 28/30 |
| soft, real-future search | 6698 +- 230 | 7248 +- 301 | 338 / 359 | 35/40 / 26/30 |

- Neither transfers: everything is within one standard error of the
  base. KL(search || pi) only fell 0.098 -> 0.089, the same picture as
  Lesson 43: the policy's features do not carry what the search sees.
- Removing the foresight from the labels did not help either; the
  missing piece is representation, not label noise.
- With Lessons 42-43 and 46: the search's gain stays a play-time gain.
  Code removed after this lesson (kept in 429e3b3).
- No new checkpoint: nothing beat `scratch_f8` on both sampled and greedy.

### 48. A self-attention head learns no better; width 2 learns worse (2026-12-19/21)

From scratch with the `scratch_mem8` recipe (Lesson 33: 8 frames, 20M,
`logs/run_arch.sh`), one change each:
- `impala_attn`: the IMPALA stages, then every cell of the 16x16 map
  becomes a token (1x1 conv to 64-d plus a learned position), 2
  pre-norm self-attention blocks (4 heads), mean and max pool, FC 256.
  221k params against pool8's 627k. The idea: danger is relational
  (digger vs monster vs bag), and attention relates any two cells directly.
- `impala_pool8 --encoder-width 2`: 2.5M params, capacity alone.

Then `attn` continued exactly as mem8 was continued into `scratch_f8_lv`
(50% fresh level starts, 20M, `logs/run_attn_lv.sh`). Each table is one
evaluation batch:

| Policy | Frames | Sampled | Greedy | Life (s / g) | L1 done s / g |
|---|---:|---:|---:|---:|---:|
| `scratch_mem8` | 20M | 5272 +- 183 | 5456 +- 168 | 293 / 332 | 36/40 / 29/30 |
| attn | 20M | 4148 +- 157 | 4836 +- 242 | 253 / 306 | 3/40 / 5/30 |
| width 2 | 20M | 2131 +- 63 | 2224 +- 118 | 194 / 209 | 0/40 / 1/30 |

| Policy | Frames | Sampled | Greedy | Life (s / g) | L1 done s / g |
|---|---:|---:|---:|---:|---:|
| `scratch_f8_lv` | 40M | 5031 +- 268 | 5682 +- 251 | 298 / 322 | 30/40 / 28/30 |
| attn_lv | 40M | 3812 +- 113 | 4402 +- 193 | 232 / 297 | 0/40 / 5/30 |

- Per-life training return (ep_end, 2M windows) had attention ahead
  from 10M to 19M (26.4 vs 19.2 at 18-20M), until mem8 learned to
  finish level 1 at ~19M and jumped to ~38. Attention never did, even
  with 20M more frames on level starts: it farms points but does not
  clear the last emeralds, and its lives are shorter.
- The `avg_ret` column of the `upd` lines lags and mixes old episodes:
  compare runs on ep_end returns.
- Width 2 is behind from the start: capacity is not what is missing,
  consistent with Lesson 43. Neither architecture puts what the search
  sees into the features.
- Code removed after this lesson (kept in 14df578).

### 49. A native headless game: the environment is no longer the bottleneck (2026-12-20)

Lessons 33-48 varied the reward, the imitation target and the network,
but every run was 5-15M agent steps, single-seeded, and every search
label cost 0.4 s. The DOSBox core gives ~1000 frames/s (~290 agent
steps/s on all cores), so a 20M-frame from-scratch run took ~5 hours.
`native/` now builds the game itself from the Digger Remastered C
sources (~/git/sobomax/digger, the same code as `DIGGER.EXE`) with a
headless platform layer, and `digger_native.py` drives it:

- **Control inversion.** The game's own loop (`main.c game()`) runs on a
  ucontext coroutine; `gethrt()`, called once per game tick from
  `newframe()`, yields back to the host. One call = one game tick
  (~15 Hz; a DOSBox agent step of 4 video frames was ~0.85 tick).
- **Headless platform.** A 640x400 indexed framebuffer with the same 2x
  layout as `sdl_vid.c` (drawing is game logic: `vgagetpix` decides
  bullet and bag collisions), keys held as a bitmask, sound, recording
  and network play stubbed out (`soundackready` is always true, so the
  death sequence does not wait for the dirge; `musicflag` stays on for
  the 60-tick tombstone, as in DOSBox).
- **Randomness.** The game sets `randv = 0` at every life start; the
  hook on `recputrand` reseeds it per life from the env's seed
  (`rng=False` keeps the original: a fixed key sequence replays exactly).
- **Many games per process.** All state is in C globals, so each env is
  its own `dlopen`ed copy of `libdigger_core.dylib`. `native/vec.c` steps
  N copies on a thread pool and does frame skip, frame stacking,
  palette-gray or RGB box downsampling, death onset, episodic life
  (skipping the ~90 input-ignored death ticks) and auto-reset (optionally
  at a random level start) in C.
- **Exact snapshots.** Game heap allocations go to an arena in the
  library's own `__DATA` segment, and the coroutine stack lives there too,
  so `dg_save` / `dg_load` are a memcpy of that segment (640 KB, save +
  load 19 us). Restore-and-replay is byte-identical, including after the
  game has ended. Restores are valid into the same loaded copy only.
- **Symbolic state.** `NativeGame.state()` builds the same `GameState`
  as `extract_state_ram`, so the heuristic teacher runs unchanged.

Throughput, random actions, 160x100 gray x 4 frames rendered every step:

| | Agent steps/s |
|---|---:|
| DOSBox, all cores (Lesson 29) | ~290 |
| native, 1 thread | 17,800 |
| native, 64 envs / 8 threads | 97,600 |
| native, 256 envs / 10 threads | 113,000 |

**Fidelity.** The level layouts, backgrounds (levels 1-10) and sprites
render as in DOSBox, and a random policy lives ~110 ticks (DOSBox ~96
agent steps). The v6.4 teacher on native state (`tools/native_teacher.py`,
100 games): 2219 +- 116, life 250 ticks, level 1 cleared 100/100 but
never without dying. DOSBox (Lesson 19): 3269, 290 agent steps (~245
ticks), 20/20, 13/20 clean. The difference is one deterministic death:
the teacher's first life always ends 77 steps in, crushed by the bag it
digs under in column 4. That holds with 0-30 no-op ticks before it
starts, so it is not monster timing; the under-bag transit rule was
tuned on DOSBox's 0.85-tick steps. Later lives match DOSBox. A from-scratch
replication of `px128_ppo_scratch1` on native (`logs/run_native_rep1.sh`:
the same impala_pool8, 128x128 RGB x 4, 8 envs x 128 steps, 4 epochs,
schedules) tracks the DOSBox curve per agent step:

| Agent steps | DOSBox `scratch1` (points / life) | native `rep1` |
|---:|---:|---:|
| 183k | 175 | 161 |
| 409k | 265 | 290 |
| ~1M | 415 | 214-363 |
| 1.8-2.0M | 640 | 450-500 |
| 2.46M | 1040 (learns to clear level 1) | ~490, not yet |
| 4.1M | | 826 |
| 5M | 1640 (eval 4885) | 965 (eval 3017 +- 109, 100 games; clears level 1 in 1/100) |

Evaluated on 64 sampled games at 1.25M steps, `rep1` scores 1543 +- 28;
DOSBox `scratch1` had 1498 at 1.5M. The curves agree until `scratch1`
learned to finish level 1 at ~2.4M; `rep1` never did within 5M. It kept
improving at the plateau instead (3017 per game, lives of 339 ticks),
about where `g995` and `skip8` ended on DOSBox (see below on how
seed-dependent that jump is).

**The network is now the bottleneck.** That recipe is GPU-bound at ~320
steps/s on native too (the IMPALA stack on 128x128 trains at ~2,200
samples/s on the M4 Pro). Training-time encoders measured on MPS (fwd +
bwd, samples/s): impala_pool8 at 128x128 RGB 2.2k, at 160x100 gray 2.2k,
impala_s2 (stride-2 4x4 stem, one res block per stage) at 160x100 7.9k,
at 80x50 28.6k, NatureCNN at 160x100 13.7k. `train_native.py` is a lean
PPO for the native env (`--obs native`: the C-side gray stack at
320x200/`--down`; `--obs px128`: train_pixel's input).

| Run | Input / net | Batch | Opt. steps / sample | Steps/s | Result |
|---|---|---|---:|---:|---|
| pilot 1 | 80x50 gray, impala_s2 | 256 x 32, mb 2048, 3 ep | 1/683 | 8,100 | 1718 / game at 10M, L1 never cleared |
| pilot 2 | same | 256 x 32, mb 512, 4 ep | 1/128 | 5,750 | 2217 at 15M (eval), plateau, L1 never cleared |
| `long1` | same | 64 x 128, mb 256, 4 ep | 1/64 | 2,400* | stalled at 300-370 points / life from 1.5M to 3.4M, entropy stuck at 1.3-1.4, clip fraction 0.2-0.26; stopped |
| `abl_d4` | same | 8 x 128, mb 256, 4 ep (`rep1`'s) | 1/64 | 840* | 1637 at 1.25M, 1564 at 2.5M, 1870 at 3.75M |
| `abl_d2` | 160x100 gray, impala_s2 | same | 1/64 | 600* | 1684 at 1.25M; 400-500 points / life to 3.4M; stopped |

\* sharing the GPU with `rep1` and each other.

- Large batches waste the cheap samples: pilot 2 needed ~7x more agent
  steps than DOSBox `scratch1` for the same per-life return, so its
  wall-clock gain over the old pipeline was only ~3.5x. Sample
  efficiency per gradient step, not samples, is what the GPU buys.
- `long1` had `rep1`'s optimizer steps per sample but 8x the samples
  per update, so 8x the optimizer steps between rollouts: the policy
  moved too far each update (clip fraction twice `rep1`'s) and stopped
  improving. The number of envs is not a free knob here.
- **The cheap input is not what limits learning.** With `rep1`'s PPO
  settings, impala_s2 on 80x50 palette gray learns as fast per agent
  step as impala_pool8 on 128x128 RGB (evals 1637 vs 1543 at 1.25M) on a
  network 13x cheaper to train. 160x100 is no better than 80x50.
- **None of the native runs learned to finish level 1 within 5M steps.**
  They farm: `abl_d4` at 2.5M eats only 3-10 of level 1's emeralds per
  game, none at all after its first life, and scores from gold (500 a
  bag, 10 reward units) and kills; an emerald pays 0.5. Among the DOSBox
  from-scratch runs, `scratch1` and `mem8` made the level-1 jump within
  budget, `g995`, `skip8` and `attn` mostly did not (Lessons 33, 45, 48),
  so with one seed per arm a run that misses it says little. The
  teacher clears level 1 natively in 100/100 games, so the level is
  clearable. `logs/run_native_scale1.sh` runs 2 seeds x gamma
  0.99 / 0.995 for 20M steps each, in parallel, to measure this.

**Four seeds at 20M steps** (`scale1`: impala_s2, 80x50 gray, `rep1`'s
PPO settings; four runs share the GPU at ~1,000 steps/s each, 80M agent
steps in 5.5 h). Evals on 64 sampled games, the final one on 100:

| run | 5M | 10M | 12.5M | 15M | 17.5M | 20M (100 games) | reaches level 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| gamma 0.99, seed 1 | 1574 | 2030 | 1844 | 3077 | 2568 | 3495 +- 73 | 17% |
| gamma 0.99, seed 2 | 2022 | 1607 | 1837 | 2857 | 1755 | 3367 +- 56 | 1% |
| gamma 0.995, seed 1 | 1484 | 1728 | 1987 | 3296 | **299** | 1622 +- 27 | 0% |
| gamma 0.995, seed 2 | 1546 | 1017 | 1406 | 3007 | 2521 | 3483 +- 94 | 4% |

- All four seeds leave the farming plateau between 12.5M and 15M steps:
  3000-3500 per game, lives of 300-370 ticks, the first clean level-1
  clears. That is 5-6x the steps DOSBox `scratch1` needed for its jump,
  and none reaches `scratch1`'s 4885 (one seed, 5M steps). But the
  cheap input trains ~3.5x faster per step than `rep1`'s, so in wall
  time the two recipes are about even, and four seeds run at once.
- **gamma makes no difference at this sample size**: the 0.99 and 0.995
  seeds lie within each other's spread at every eval.
- **A seed can collapse late.** gamma 0.995 seed 1 went from 1200 to 100
  per life within ~80k steps at 17.4M. Per-update KL stayed ~0.001 and
  the clip fraction under 0.1, so this was not one bad update. After the
  collapse every death in the probes is on the top row (y=18), 160-190
  ticks into a life, after eating 0-5 emeralds: the policy runs up to
  the top tunnel and waits for the monsters. By 20M it had partly
  recovered (1622). With one seed per arm, this run alone would have
  read "gamma 0.995 is bad". Keep the best checkpoint by eval, not the
  last one.
- Seed spread at a fixed step is large (1607-2030 at 10M, 299-3296 at
  17.5M), larger than most differences the single-seed DOSBox ablations
  in Lessons 30-48 reported. Those verdicts need replicating at several
  seeds, which the native env now makes affordable.

**Yardstick: the DOSBox checkpoints on the native game**
(`tools/native_yardstick.py`). It feeds a `train_pixel` checkpoint its
own input: the 640x400 screen in DOSBox's colours (the VGA DAC expands
128 to 130, 64 to 65), area-resized and truncated as `preprocess_uint8`
does, the checkpoint's frame offsets, and the stack refilled after each
death. Preprocessed native and DOSBox frames agree on 99.2% of pixels
(the rest are moving sprites). Full 3-life games from level 1, 100
each:

| policy | ticks / step | sampled | greedy | life (steps, s / g) | L1 done (s / g) |
|---|---:|---:|---:|---:|---:|
| `scratch_f8` on DOSBox (Lesson 46) | - | 6516 +- 224 | 7298 +- 243 | 321 / 346 | 34/40 / 27/30 |
| `scratch_f8` native | 1.0 | 6311 +- 172 | 7023 +- 136 | 334 / 363 | 86 / 95 |
| `scratch_f8` native | 0.855 | 4955 +- 188 | 5510 +- 176 | 350 / 378 | 78 / 94 |
| `scratch_f8` native | 0.75 | 4467 +- 174 | | 375 | 67 |
| `scratch_f8` native, original RNG (`randv` = 0 each life) | 0.855 | 5082 +- 195 | | 368 | |
| `scratch_f4` (`scratch1`) on DOSBox (Lesson 33) | - | 4885 | 5499 | 267 / 289 | |
| `scratch_f4` native | 1.0 | 2899 +- 151 | 2512 +- 133 | 263 / 249 | 46 / 33 |
| `rep1` (native-trained, 5M) | 1 | 3017 +- 109 | 3065 | 339 (ticks) | 1 |
| `scale1` best seed (native-trained, 20M) | 1 | 3495 +- 73 | | 361 (ticks) | 17 |

- **One game tick per DOSBox agent step** is the mapping that reproduces
  `scratch_f8`: score, life length and level-1 completion all match
  DOSBox within noise. With 0.855 ticks per step (about 15% of steps
  repeat a frame) it loses 20%. Whether monsters reseed each life makes
  no difference.
- **`scratch_f8` transfers; `scratch_f4` does not**: it keeps its life
  length but loses 40% of its score, at either ratio. It lands where
  `rep1`, its native replica, ended (2899 vs 3017). So `rep1` did match
  `scratch1`, measured on the same game; `scratch1`'s 4885 comes from
  something on DOSBox that the native game does not reproduce and that
  `scratch_f8` (trained longer, with level starts) does not rely on.
  Not found yet.
- **No native-trained run beats `scratch_f8`**: the best, 3495 after
  20M steps, is 55% of `scratch_f8`'s 6311 on the same game, though
  above `scratch_f4`'s 2899 there.

### 50. Distilling scratch_f8 into other networks: width, not the 80x50 input, limits the cheap one (2026-12-21)

Can a network mimic a policy known to be good, apart from whether RL
finds it? `tools/distill_native.py` distils `scratch_f8` into a
`train_native.py` student on the native game, DAgger-style: 64 games
in lockstep at one tick per step, the teacher on its DOSBox-style
input, the student on its own input of the same screen (checked equal
pixel for pixel to `NativeVecEnv`'s), beta (P(teacher acts)) 1 -> 0
over 6 rounds, every state labelled with the teacher's distribution
and value, KL(teacher || student) + 0.5 x value MSE on a 200k FIFO
buffer. 60 rounds x 64 games x 256 steps = ~1M labelled states each
(`logs/run_distill1.sh`). Agreement and KL are measured on each round's
fresh states before training on them; 100-game evals with
`train_native.py eval`.

| student | input | params | agree / KL (end) | sampled | greedy | time |
|---|---|---:|---:|---:|---:|---:|
| `scratch_f8` (teacher, native, Lesson 49) | 128x128 RGB x 8 | | | 6311 +- 172 | 7023 +- 136 | |
| impala_s2 | 80x50 gray x 8 | 226k | 75% / 0.38 | 2099 +- 69 | 2934 +- 49 | 22 min |
| impala_s2 width 2 | 80x50 gray x 8 | 565k | 88% / 0.13 | 4413 +- 157 | 5815 +- 144 | 25 min |
| NatureCNN | 160x100 gray x 8 | 2.4M | 85% / 0.19 | 4719 +- 154 | **6210 +- 145** | 22 min |
| impala_pool8 (teacher's net, native colours) | 128x128 RGB x 8 | 627k | 89% / 0.11 | 4526 +- 147 | 5215 +- 171 | 95 min |

- **Every student but the narrow impala_s2 gets 75-88% of the teacher's
  greedy score from ~1M labelled states, in under half an hour**, above
  every native RL run (best 3495 after 20M steps, Lesson 49).
- **The cheap setup's limit is width, not resolution**: the same 80x50
  input with twice the channels goes from 2934 to 5815 greedy and from
  75% to 88% agreement. The narrow impala_s2 was still improving at 1M
  states, the others had nearly flattened.
- Greedy beats sampled by 20-30% for every student (the teacher: 11%):
  the students' distributions are flatter than the teacher's where it
  matters; the residual KL sits in the decisive states.
- The students are `train_native.py` checkpoints, so the next step is
  PPO from them (`--load`): distil, then improve with RL on the fast
  game.

### 51. scratch_f8's recipe on the native game: level starts help, 8 frames do not (2026-12-21)

`logs/run_native_f8recipe.sh`, 4 seeds in parallel, impala_s2 on 80x50
gray (width 1), `scale1`'s PPO settings. A: from scratch with 8 frames
at 0,1,2,3,6,10,16,24 (`--offsets`), 15M steps. B: from A's best-by-eval
checkpoint (the last one, for every seed), 30% of games start at a
random fresh level 2-10, lr 1.5e-4, ent 0.003 -> 0.002, 10M steps.
Evals are full games from level 1, 64 games, the last 100:

| seed | A 15M | B 2.5M | B 5M | B 7.5M | B 10M sampled (100) | greedy | life (ticks) | mean level (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2836 | 1726 | 1077 | 2585 | 3053 +- 44 | 3137 | 231 | 1.00 |
| 2 | 2641 | 1887 | 2913 | 3535 | 3892 +- 59 | 3944 | 287 | 1.01 |
| 3 | 3612 | 1679 | 3419 | 4016 | **4662 +- 127** | 4618 | 413 | 1.03 |
| 4 | 3271 | 2642 | 3189 | 3512 | 3923 +- 64 | 3992 | 371 | 1.18 |

- **8 frames change nothing**: A's 15M evals average 3090 vs 3059 for
  `scale1`'s 4 frames, same plateau, same late jump.
- **Level starts help**: every seed dips for the first ~2.5M steps (as
  `scratch_f8_lv` did on DOSBox) and then passes where it started, +27%
  on average (3090 -> 3883). Seed 3, 4662, is the best native-trained
  policy so far, at 74% of `scratch_f8`'s 6311 on the same game.
- But they score it differently: lives of 230-410 ticks, yet the mean
  level is 1.0-1.2. They stay on level 1 farming bags and monsters
  rather than clearing it, where `scratch_f8` finishes level 1 in 86%
  of games. Lesson 50's width-1 student, at 42% of `scratch_f8`'s
  greedy score, says this network cannot represent `scratch_f8`'s
  policy anyway; width 2 could (83%).

### 52. Expert recordings replay exactly, but cloning them wrecks the policy (2026-12-22)

**The recordings.** Digger Remastered's .drf files store, per life, the
randv it started with and run-length coded per-tick input. The native
core now replays them (`dg_play`, record.c's playback from a memory
buffer; `NativeGame.play` / `play_last`). `tools/drf_replay.py` replays
upstream's `tests/data`: all 22 single-player files end on exactly the
expected score and level (0 to 3,333,300, level 353). digger.org's hall
of fame (`fame.html`, `digextra.zip`) has the same files (CRLF line
endings) plus `b1551225.drf` (1,551,225, level 161), which also replays
exactly (kept in `data/drf/`, not in git). 22 single-player games, 17
above 1M points, 4.0M alive ticks. Recorded input: no key 33%, up /
right / left / down 18 / 17 / 16 / 14%, fire 1.6% (with a direction
0.5%, mapped to FIRE). Replaying through the keyboard path instead
(`dg_play_keys`, the recording supplying only randv) reproduces the
small games exactly (3100, 9150, 27700, 92000 over 9 levels), so the
per-tick labels are aligned with the frames.

**Cloning** (`tools/expert_bc.py`, `logs/run_bc1.sh`): 64 replays in
lockstep through random files, the student's input of each alive tick
labelled with the recorded input, a 300k shuffle buffer, cross-entropy,
k1859075 held out. Started from Lesson 50's NatureCNN student of
`scratch_f8`, 20M samples drawn from 5M states (~1.2 passes):

| policy | sampled | greedy | life |
|---|---:|---:|---:|
| NatureCNN student of `scratch_f8` (start) | 4719 +- 154 | 6210 +- 145 | 280 |
| after expert BC | 336 +- 28 | 642 +- 27 | 134 |

- Buffer accuracy reached 93%, held-out accuracy swung between 5% and
  88% on small windows: the replays are deterministic, every pass sees
  the same states, and it memorised them.
- On level-1 states of all files the cloned net matches the experts on
  55% of ticks, the `scratch_f8` student on 26%. The two play unlike
  each other: the student never stands still (0.1% NOOP), the experts
  do on 18% of level-1 ticks. Per-tick expert labels look mostly
  unpredictable from the screen: input between grid cells has no
  effect in Digger until the digger reaches the next cell, so most
  ticks' labels are free choices, which a cloner learns as noise.
- 99% of the expert ticks are past level 1 (faster monsters, the 8
  maps repeating), while evaluation starts at level 1.
- Usable next: expert trajectories as start states (no imitation; a
  replay inside each training env up to a chosen tick, then hand over),
  or cloning only the ticks where input acts (grid-aligned), or as a
  small auxiliary loss during PPO rather than an initialisation.

### 53. Per-source value heads (HRA) beat one critic, a death head plus level starts gives the best native policy; GRPO from expert states only removes sampling slips (2026-12-23)

**Reward by source.** `native/scores_acc.c` compiles the game's scores.c
with each scoring call (emerald 25, octave 250, gold 500, kill 250,
bonus-mode eat 200 x n, cherry 1000) also counted per source, without
patching upstream; `NativeVecEnv.step` returns `info["src"]`, points per
step by source. They sum to the reward on every step (5000 random steps x
64 envs), and the 22 recordings still replay exactly.

**HRA** (van Seijen et al. 2017, Ms. Pac-Man): `train_native.py --heads
hra` gives the critic one linear head per source group (emerald + octave,
gold, monster = kill + eat + cherry), each with its own GAE; the policy's
advantage is their sum (HRA's fixed-sum aggregator). `--death-head D` adds
a head for -D per death with its own gamma (`--death-gamma`).
`logs/run_native_hra1.sh`: `scale1`'s exact config (impala_s2, 80x50 gray
x 4, 8 envs x 128, gamma 0.99), 20M steps, 4 runs sharing the machine.
Final evals on 100 games (`train_native.py eval`, as `scale1`'s):

| run | 5M | 10M | 15M | 17.5M | final sampled | final greedy | life | L1 clean (s / g) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale1` gamma 0.99 seed 1 (one critic) | 1574 | 1500 | 2568 | 3077 | 3495 +- 73 | - | 361 | 17 / - |
| `scale1` gamma 0.99 seed 2 | 2022 | 1668 | 1755 | 2857 | 3367 +- 56 | - | | 1 / - |
| hra seed 1 | 1645 | 2178 | 2839 | 3818 | **4393 +- 118** | 4599 | 431 / 442 | 29 / 49 |
| hra seed 2 | 1918 | 2174 | 2055 | 2620 | 2832 +- 64 | 2982 | 278 / 293 | 0 / 0 |
| hra + death head (-5, gamma 0.995) seed 1 | 927 | 1723 | 3209 | 3500 | 4353 +- 175 | 4456 | 448 / 458 | 10 / 9 |
| hra + death head seed 2 | 1503 | 2413 | 3134 | 3592 | 4365 +- 112 | 4529 | 457 / 472 | 17 / 15 |

- **Splitting the critic helps**: 3 of 4 HRA runs end at ~4,400, 25%
  above the best single-critic seed of any native config at 20M
  (`scale1`, Lesson 49), with lives ~450 ticks against ~360. hra seed 1
  clears level 1 without a death in 49/100 greedy games, the most of any
  native-trained policy. Seed 2 stayed on the farming plateau, as half
  of `scale1`'s seeds did until 15M; seed variance is still large.
- **The death head lags early, then catches up**: ~half the score at 5M
  (as gamma 0.995 did in Lesson 33), equal at 20M, both seeds out of
  the plateau, the longest lives (448-457). Unlike Lesson 36's death
  penalty, its value is learned from the start in its own head, so it
  never wrecks the policy.
- Still below `scratch_f8` natively (6311 / 7023), which had 5M DOSBox
  steps plus 40M of level-start fine-tuning and the pool8 network.

**Then level starts** (`logs/run_native_hra1B.sh`: Lesson 51's phase B
from each 20M checkpoint, same heads: 30% of games at a random level
2-10, lr 1.5e-4, ent 0.003 -> 0.002, 10M steps). Final on 100 games:

| run | 2.5M | 5M | 7.5M | final sampled | final greedy | life (s / g) | L1 clean (s / g) |
|---|---:|---:|---:|---:|---:|---:|---:|
| hra seed 1 | 1651 | 2421 | 3991 | 4518 +- 108 | 4640 | 419 / 417 | 31 / 24 |
| hra seed 2 | 2271 | 2359 | 2316 | 2530 +- 49 | 2573 | 283 / 284 | 1 / 2 |
| hra + death head seed 1 | 3126 | 3129 | 3901 | 5055 +- 195 | 4582 | 499 / 466 | 21 / 21 |
| hra + death head seed 2 | 3561 | 4038 | 4422 | **5511 +- 160** | **5625** | **567 / 589** | 48 / 44 |
| Lesson 51 phase B (one critic, 8 frames), best of 4 | | | | 4662 | 4618 | 413 | |
| `scratch_f8` natively (Lesson 49) | | | | 6311 | 7023 | 334 / 363 | |

- **Level starts pay off with the death head**: both death-head seeds
  gain 700-1150 sampled; the two plain-HRA seeds gain ~100 or lose.
  hrad seed 2 is the best native-trained policy so far (5511 / 5625),
  the first above 5000.
- **It plays differently from scratch_f8**: lives 567-589 ticks against
  334-363, and 44-48/100 deathless level-1 clears against 2-4/200. It
  scores less because it collects less per life (Lesson 35: scratch_f8
  trades lives for gold and kills).
- Every run dips at 2.5M as the new levels arrive (as in Lesson 35)
  and recovers by the end.

**GRPO on scratch_f8 from expert start states** (`tools/grpo_native.py`):
P slots, each of G=8 native copies replaying the same hall-of-fame
recording in lockstep (deterministic, so the copies are identical); each
iteration a slot advances its recording 150-600 ticks (levels 1-10,
standard-rule recordings only, `play_flags() == 0`; k1859075 held out),
snapshots, hands over (`dg_play_stop`), plays G sampled rollouts, then
restores and the recording carries on. grpoLt2's reward (0.02 x points,
death 10 + 15 x share of the horizon not lived, survivors bootstrapped
with the PPO critic), clipped loss + 0.1 k3 KL to the start. 200 fresh
games (seed 7) per row:

| run | sampled | greedy | life (s / g) |
|---|---:|---:|---:|
| `scratch_f8` | 6269 +- 121 | 7141 +- 98 | 329 / 354 |
| `xg1`: 8 slots, H=128, 300 iters (1.5 h) | **6610 +- 116** | 7068 +- 98 | 345 / 361 |
| `xg2`: 6 slots, H=256, 200 iters | 6300 +- 125 | - | 332 / - |

- Same as Lesson 30: GRPO fixes sampling slips (+340 sampled, ~2 SE)
  and leaves greedy play where it was. On the 64 games watched during
  training xg1 read 6959 vs 6138; the fresh games halve that.
- Expert states are hard for the policy: 30-55% of 128-step rollouts
  die, so every group carries signal,
  but doubling the horizon to 256 did not help.

## Lessons ported from ../snake (2026-08-31)

The snake project ran the same recipe on a much cheaper simulator and
got 40× the experiment count out of it. Its README's findings #16-18 are
about *architecture*; here is which of them transfer to Digger and which
do not.

| Snake finding | Transfers? | Why / what it becomes here |
|---|---|---|
| #16 egocentric (head-centred) obs beats allocentric | **yes** | Same failure mode is latent in `SymbolicAgent`: `Flatten -> Linear(64*10*15, 128)` gives every board position private weights, so "monster one tile to my left" has to be relearned at each of the 150 positions. `--egocentric` pastes the 10×15 board into a 19×29 canvas with the digger pinned at the centre, plus an off-board plane. |
| #17 weight-tied conv iterator + head-local readout | **yes** | The 3-conv trunk has a 7-tile receptive field on a 15-wide board — it physically cannot relate the digger to an emerald across the map. `--arch iter` applies one shared residual block `--iter-steps` times (range grows with iterations, not parameters) and reads out a 7×7 window around the centre + a global mean-pool. **232k params vs 4.58M** for the egocentric CNN. |
| #17/#18 canonical (rotate-to-face-up) obs | **no** | Snake is rotation-symmetric; Digger is not. Gravity is real here — bags fall *down*, the under-bag transit rule is a statement about the vertical axis. Rotating the board would destroy the single most safety-relevant structure. Egocentric translation invariance is the part that survives. |
| #18 drop the engineered distance channel, let the net infer routing | **untested here, plausible** | Digger's symbolic obs has no distance channel to drop, but the analogue is `--shaping-coef` (Manhattan-to-emerald reward shaping). If the iterator can route by itself, the shaping term is a crutch at best and a distractor at worst. |
| #9 BC capacity wall — 15k too small, 300k-1.2M memorises, 4.78M generalises | **caution** | Read together with our own Lesson 7 (width-2 NatureCNN scored 483 vs width-1's 783) the resolution is *samples per parameter*, not parameter count: snake's 4.78M win came with 600k samples. Our pixel runs had 30k. Scale the net only alongside the DAgger budget. |
| #11 DAgger overtrains past a saturation point | **yes** | Matches our Lesson 11b, where mid-evals were still climbing at iter 3. The rule is the same: watch rollout agreement, early-stop when it stalls, don't fix the iteration count in advance. |
| #12/#15 `--save-best`, γ=0.997 for long horizons, vectorised envs | **yes** | `--save-best` was already worth 100 points on the pixel PPO run. γ=0.997 matters as soon as the objective is survival (see below). Vectorised symbolic envs are still not wired — one DOSBox process per env makes it the expensive one. |
| #14 eval seeds must be disjoint from collection seeds | **N/A but watch it** | Digger has no seed stream we control; DOSBox timing supplies the variation. Our equivalent hazard is the cross-session drift caveat above. |
| #15 pure reward learns new behaviour *once a navigation core exists* | **the load-bearing one** | Snake's from-scratch PPO never learned to play (ppo04: 1.4), but reward-only *fine-tunes* from a competent base learned genuinely new behaviour (2-apple routing 37 → 53; death rate 82% → 12%). That is exactly the shape of the survival experiment below, and the reason it is run both from scratch and from a BC init. |

## Reward strategies: what is the agent actually being paid for?

Every run before this one was paid in game score (plus emerald-distance
shaping). `SymbolicDiggerEnv` now decomposes the reward so the objective
itself is an experimental variable:

```
reward = score_weight * (game score delta)
       + shaping_coef * (Manhattan distance closed toward an emerald)
       + survival_reward     (per agent step that didn't end a life)
       - time_penalty
       - death_penalty       (on any life loss)
```

`--score-weight 0 --shaping-coef 0 --survival-reward 0.01` is the pure
**"maximise frames survived"** objective: the game's score is invisible
to the agent and the only thing that matters is not dying.

Two mechanics make this work:

- **γ=0.997, not 0.99.** With a constant per-step reward the return *is*
  the (discounted) episode length, so the discount horizon is the
  objective. At γ=0.99 the agent cannot see past ~100 steps — shorter
  than a single teacher life.
- **`--max-episode-steps` + truncation-aware GAE.** A survival-paid
  policy that finds a safe corner would otherwise run one episode for
  the whole job. The cap bounds it, and GAE bootstraps `V(s')` at the
  cut instead of treating it as death — without that the agent is taught
  that surviving to the cap is exactly as bad as dying there.

**The number to beat:** the v6 teacher survives a mean of **280 agent
steps per life** (median 267, max 488, n=60 from
`logs/deathlog_v6_baseline.jsonl`) — and it is *trying* to die, in the
sense that it walks into risk to collect emeralds. A random policy
already survives ~195. Survival-only training that lands between those
has learned nothing; the interesting question is whether it clears the
teacher, and whether it does so by playing well or by hiding.

### Result: survival-only reward is strictly dominated (2026-08-31)

Six 500k-step arms, all launched the same session, evaluated the same
session with `evaluate.py` over 20 full 3-life games each
(stochastic sampling). Life length is agent steps between deaths, n=60
lives per row.

| Policy | Game score | Life length | Notes |
|---|---:|---:|---|
| SmartHeuristic v6.4 (teacher) | **1362 ±133** | **266.6 ±8.8** | same-session reference |
| **Symbolic BC clone, v6.4 teacher** | **1175 ±84** | **259.2 ±8.9** | 95.4% teacher acc, **no PPO at all** |
| `score_ctrl` (old recipe, no BC) | 712 ±21 | 230.6 ±1.1 | see the degenerate-loop note below |
| `surv_ego` (survival only, egocentric) | 312 ±52 | 237.2 ±6.2 | best survival arm |
| `surv_score` (survival + score×0.02) | 282 ±44 | 227.8 ±3.2 | |
| `surv_bcinit` (survival only, **from the BC clone**) | 239 ±65 | 210.8 ±7.0 | started at 1175/259 |
| `surv_iter` (survival only, iterator) | 155 ±28 | 203.3 ±2.9 | collapsed to NOOP @55% |
| `surv_alloc` (survival only, allocentric) | 146 ±29 | 215.8 ±3.8 | never left uniform policy |
| Random policy | 124 ±44 | 194.4 ±4.8 | same-session floor |

Reading the life-length column: **the arms trained to maximise lifetime
are worse at lifetime than the arms that were never trained for it.**
The BC clone, which only ever imitated an emerald-collecting teacher,
survives 259 steps; the best pure-survival arm manages 237, and the
allocentric one 216 against a random floor of 194.

`surv_bcinit` is the decisive run. It *started* from the 1175-score /
259-life BC clone and 500k steps of anchor-free survival PPO took it to
239 / 211 — it made the policy worse at the exact quantity it was being
paid for.

**Why: standing still is the degenerate optimum, and Digger punishes it
only weakly.** A constant `+c` per step is identical across all six
actions, so the only thing that distinguishes them is the truncated tail
at death — a tiny, heavily delayed advantage. Tracking the modal action
across training tells the story:

| Arm | first 20 updates | last 20 updates |
|---|---|---|
| `surv_alloc` | UP @23% | DOWN @24% (still uniform) |
| `surv_ego` | UP @21% | LEFT @27% |
| `surv_iter` | RIGHT @23% | **NOOP @55%** |
| `surv_bcinit` | UP @44% | **NOOP @38%** |
| `score_ctrl` | NOOP @22% | **FIRE @61%** |

The two survival arms that never committed stayed at entropy 1.72-1.74
against a 1.79 maximum — a barely-perturbed uniform policy. The two that
did commit, committed to NOOP. `--max-episode-steps 2000` was never hit
in any of the six runs, so hiding never even survived long enough to be
truncated.

**Snake's finding #15 was mis-ported, and that is the lesson.** Snake's
death-averse fine-tune was `--reward-eat 1 --reward-die -5
--reward-step 0.005` — it *kept the task reward*, and the step bonus was
~8% of the food reward. Snake never ran a zero-task-reward arm. Survival
is a useful *auxiliary* term on top of a task reward; as the sole
objective it selects for inaction.

Two side-findings worth recording:

- **`score_ctrl` is a degenerate loop, not a policy.** Its best-by-score
  checkpoint evals at 712 — respectable next to the README's 250-290 for
  the same recipe — but its life length is 230.6 **±1.1**, median 232,
  max 239. Sixty lives all ending within nine steps of each other is a
  fixed action cycle (FIRE @61%) that dies on a timer, not a policy that
  reacts. In-trainer game score also regressed 175 → 51 over the run;
  `--save-best` is the only reason there is a usable checkpoint at all.
- **The architecture A/B is inconclusive *from these runs*.** Under
  identical survival reward, egocentric CNN (237.2 life) beat
  allocentric (215.8) beat iterator (203.3), which is the predicted
  ordering for the first two — but all three sit in the
  "learned-almost-nothing" band, so the comparison is measuring which
  net degrades most gracefully under a no-signal objective, not which
  encodes Digger better. The architecture question has to be re-asked in
  the BC setting, where there is real signal (in flight).

### The actual headline: symbolic BC on the v6.4 teacher

The control run buried in the table above is the best symbolic result
this project has produced. **A plain BC clone of SmartHeuristic v6.4 —
60k samples, 10 epochs, no PPO, no DAgger — evaluates at 1175 ±84 game
score, 86% of the same-session teacher's 1362.** For comparison the
previous symbolic best was 891 (BC + PPO + anchor, v5-teacher era) and
the best pixel result is 1042.

This confirms Lesson 11a from the other direction: the teacher upgrade
propagates straight through to the student, and on symbolic obs the
imitability is high enough (95.4% action accuracy) that BC alone gets
most of the way. It also re-frames every PPO result here — the bar for
"PPO helped" is now 1175, not 891.

## How to run the symbolic path

### Watch / evaluate

```bash
python watch.py teacher                     # the teacher
python watch.py data/checkpoints/dagger3/ppo_sym_final.pt --overlay
python evaluate.py teacher --episodes 20    # same-session baseline
python evaluate.py data/checkpoints/dagger3/ppo_sym_final.pt --episodes 20
```

### Symbolic BC -> DAgger -> PPO

```bash
# 1. BC on teacher traces (~2 min to collect 200k steps on 8 cores).
for i in $(seq 0 7); do
  python collect.py --out data/traces/bc_v1_$i.npz --steps 25000 \
      --explore 0.05 --seed $i &
done; wait
python train_symbolic.py --total-timesteps 0 --bc-epochs 20 \
  --bc-traces data/traces/bc_v1_{0..6}.npz --bc-val data/traces/bc_v1_7.npz \
  --run-name bc_v1

# 2. DAgger round k: the previous student drives, the teacher labels,
#    retrain on everything (k = 1, 2, 3; see Lesson 18).
for i in $(seq 0 7); do
  python collect.py --out data/traces/dagger1_$i.npz --steps 25000 \
      --explore 0.05 --seed $((100+i)) \
      --student data/checkpoints/bc_v1/ppo_sym_final.pt &
done; wait
python train_symbolic.py --total-timesteps 0 --bc-epochs 15 \
  --bc-traces data/traces/{bc_v1_{0..6},dagger1_{0..6}}.npz \
  --bc-val data/traces/{bc_v1_7,dagger1_7}.npz --run-name dagger1

# 3. PPO fine-tune.
python train_symbolic.py --total-timesteps 2000000 \
  --load-agent data/checkpoints/dagger3/ppo_sym_final.pt \
  --value-warmup-updates 10 --bc-epochs 0 \
  --bc-traces data/traces/dagger3_{0..7}.npz \
  --bc-anchor-coef 0.3 --bc-anchor-final 0.05 \
  --score-weight 0.02 --shaping-coef 0 --lr 1e-4 \
  --ent-coef 0.001 --ent-coef-final 0.0005 \
  --save-best --best-metric score --run-name ppo_ft1
```

### Near-death scenarios

```bash
# Capture save states N steps before each death, then check that a policy
# can escape them at all before training on them (Lesson 12b).
python -m tools.collect_death_states --out data/scenarios/deaths.pkl \
  --deaths 80 --lookbacks 15,25,40,60 \
  --policy ckpt --checkpoint data/checkpoints/dagger3/ppo_sym_final.pt
python -m tools.collect_death_states --out data/scenarios/deaths.pkl --probe \
  --policy ckpt --checkpoint data/checkpoints/dagger3/ppo_sym_final.pt
# Train with --resume-from data/scenarios/deaths.pkl --resume-prob 0.2
```
