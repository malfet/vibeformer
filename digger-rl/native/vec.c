/* Vectorised headless Digger: N game instances stepped by a thread pool.
 *
 * Each instance is its own dlopen'ed copy of libdigger_core.dylib (the game
 * keeps all state in globals, so one copy = one game). The host (Python)
 * makes the copies; this file loads them and does, per vec_step:
 *   action -> held keys for `skip` game ticks, reward = score delta,
 *   death onset (digger alive -> not alive), episodic-life fast-forward
 *   through the death sequence, game-over / truncation auto-reset (optionally
 *   at a random start level), observation = last `stack` frames, each the
 *   320x200 game screen in palette gray or RGB, box-downsampled by `down`.
 */

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*reset_fn)(int, uint32_t, int);
typedef void (*tick_fn)(uint8_t);
typedef const uint8_t *(*screen_fn)(void);
typedef void (*info_fn)(int32_t *);

enum {
  I_SCORE, I_LIVES, I_LEVEL, I_LEVDONE, I_ALIVE, I_DEATHSTAGE, I_X, I_Y,
  I_H, I_V, I_EMERALDS, I_TICKS, I_RUNNING, I_PALETTE, I_INTEN, I_DEAD,
  I_BONUSMODE, I_RECHARGE, I_SRC0, I_NSRC = 6, I_N = I_SRC0 + I_NSRC
};

/* Per-env outputs, int32 each (OUT_N per env). */
enum {
  O_DONE,       /* episode ended (death onset with episodic life, game over, trunc) */
  O_GAMEOVER,   /* the game itself ended or was truncated: next obs is a new game */
  O_DEATH,      /* a death onset happened this step */
  O_SCORE,      /* game score after the step */
  O_LIVES, O_LEVEL, O_EP_TICKS, O_GAME_TICKS, O_LEVEL_UP, O_DIGX, O_DIGY,
  O_LIFE_TICKS, /* ticks alive in the current (or just ended) life */
  O_SRC0,       /* points this step by source (headless.h HL_SRC_*), 6 */
  O_N = O_SRC0 + 6
};

/* action index -> INPUT_CTRL_* bits, DiggerEnv's order:
 * NOOP, LEFT, RIGHT, UP, DOWN, FIRE. */
static const uint8_t ACTION_KEYS[6] = {0, 0x08, 0x04, 0x01, 0x02, 0x10};

/* VGA palettes from sdl_vid.c: [pal][inten][16][3]. */
static const uint8_t PAL[2][2][16][3] = {
 {{{0,0,0},{0,0,128},{0,128,0},{0,128,128},{128,0,0},{128,0,128},{128,64,0},
   {128,128,128},{64,64,64},{0,0,255},{0,255,0},{0,255,255},{255,0,0},
   {255,0,255},{255,255,0},{255,255,255}},
  {{0,0,0},{0,0,255},{0,255,0},{0,255,255},{255,0,0},{255,0,255},{255,128,0},
   {196,196,196},{128,128,128},{128,128,255},{128,255,128},{128,255,255},
   {255,128,128},{255,128,255},{255,255,128},{255,255,255}}},
 {{{0,0,0},{0,128,0},{128,0,0},{128,64,0},{0,0,128},{0,128,128},{128,0,128},
   {128,128,128},{64,64,64},{0,255,0},{255,0,0},{255,255,0},{0,0,255},
   {0,255,255},{255,0,255},{255,255,255}},
  {{0,0,0},{0,255,0},{255,0,0},{255,128,0},{0,0,255},{0,255,255},{255,0,255},
   {196,196,196},{128,128,128},{128,255,128},{255,128,128},{255,255,128},
   {128,128,255},{128,255,255},{255,128,255},{255,255,255}}},
};

struct env {
  reset_fn reset;
  tick_fn tick;
  screen_fn screen;
  info_fn info;
  int32_t inf[I_N];
  uint32_t seed;        /* per-env RNG for resets */
  int32_t ep_ticks;
  int32_t life_ticks;
  uint8_t *frames;      /* stack ring: stack * C*H*W */
  int head;             /* index of the newest frame in the ring */
};

struct vec {
  int n, nthreads;
  int skip, stack, down, rgb, H, W, C;
  int episodic_life, max_ep_ticks, max_level, rng_mode;
  float start_prob;     /* P(new game starts at a random level 2..max_level) */
  struct env *envs;
  /* thread pool */
  pthread_t *threads;
  pthread_mutex_t mu;
  pthread_cond_t cv_go, cv_done;
  int generation, pending, quit;
  /* current call */
  const int64_t *actions;
  uint8_t *obs_out;
  float *rew_out;
  int32_t *out;
  int op;               /* 0 = step, 1 = reset all */
};

static uint32_t xs(uint32_t *s)
{
  uint32_t x = *s ? *s : 0x12345u;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  return *s = x;
}

/* Render the env's screen into frame slot `slot` of its ring. */
static void render(struct vec *v, struct env *e, uint8_t *dst)
{
  const uint8_t *scr = e->screen();
  const uint8_t (*pal)[3] = PAL[e->inf[I_PALETTE] & 1][e->inf[I_INTEN] ? 1 : 0];
  int d = v->down, H = v->H, W = v->W, x, y, i, j;
  /* palette gray (HISTORY Lesson 26): keeps all 8 game colours apart */
  uint16_t gray[16];
  for (i = 0; i < 16; i++)
    gray[i] = (uint16_t)(0.1846f * pal[i][0] + 0.7231f * pal[i][1] +
                         0.0923f * pal[i][2] + 0.5f);
  for (y = 0; y < H; y++)
    for (x = 0; x < W; x++) {
      uint32_t acc[3] = {0, 0, 0};
      for (j = 0; j < d; j++) {
        /* game pixel (gx, gy) is screen pixel (2gx, 2gy) */
        const uint8_t *row = scr + (2 * (y * d + j)) * 640 + 2 * x * d;
        for (i = 0; i < d; i++) {
          uint8_t c = row[2 * i] & 15;
          if (v->rgb) {
            acc[0] += pal[c][0]; acc[1] += pal[c][1]; acc[2] += pal[c][2];
          } else
            acc[0] += gray[c];
        }
      }
      if (v->rgb) {
        int k;
        for (k = 0; k < 3; k++)
          dst[(k * H + y) * W + x] = (uint8_t)(acc[k] / (d * d));
      } else
        dst[y * W + x] = (uint8_t)(acc[0] / (d * d));
    }
}

static size_t frame_size(struct vec *v) { return (size_t)v->C * v->H * v->W; }

static void push_frame(struct vec *v, struct env *e, int fill)
{
  size_t fs = frame_size(v);
  int k;
  e->head = (e->head + 1) % v->stack;
  render(v, e, e->frames + e->head * fs);
  if (fill)
    for (k = 0; k < v->stack; k++)
      if (k != e->head)
        memcpy(e->frames + k * fs, e->frames + e->head * fs, fs);
}

/* obs layout per env: (stack*C, H, W), oldest first. */
static void write_obs(struct vec *v, struct env *e, uint8_t *dst)
{
  size_t fs = frame_size(v);
  int k;
  for (k = 0; k < v->stack; k++) {
    int idx = (e->head + 1 + k) % v->stack;
    memcpy(dst + k * fs, e->frames + idx * fs, fs);
  }
}

/* Tick with no keys until the digger is alive (start of game / respawn).
 * Returns 0 if the game ended instead. */
static int run_until_alive(struct env *e, int limit)
{
  int t;
  for (t = 0; t < limit; t++) {
    e->info(e->inf);
    if (!e->inf[I_RUNNING] || e->inf[I_LIVES] == 0)
      return 0;
    if (e->inf[I_ALIVE])
      return 1;
    e->tick(0);
  }
  return 0;
}

static void new_game(struct vec *v, struct env *e)
{
  int lev = 1;
  if (v->max_level > 1 && v->start_prob > 0 &&
      (xs(&e->seed) & 0xffffff) < v->start_prob * 0x1000000)
    lev = 2 + (int)(xs(&e->seed) % (uint32_t)(v->max_level - 1));
  e->reset(lev, xs(&e->seed), v->rng_mode);
  run_until_alive(e, 1000);
  e->ep_ticks = 0;
  e->life_ticks = 0;
  push_frame(v, e, 1);
}

static void step_env(struct vec *v, int i)
{
  struct env *e = &v->envs[i];
  int32_t *o = v->out + (size_t)i * O_N;
  uint8_t keys = ACTION_KEYS[v->actions[i] % 6];
  int32_t score0, level0, t, src0[I_NSRC];
  int death = 0, gameover = 0, done;

  memset(o, 0, O_N * sizeof(int32_t));
  e->info(e->inf);
  score0 = e->inf[I_SCORE];
  level0 = e->inf[I_LEVEL];
  memcpy(src0, e->inf + I_SRC0, sizeof(src0));
  for (t = 0; t < v->skip; t++) {
    int was_alive = e->inf[I_ALIVE];
    e->tick(keys);
    e->ep_ticks++;
    e->life_ticks++;
    e->info(e->inf);
    if (was_alive && !e->inf[I_ALIVE]) {
      death = 1;
      break;
    }
    if (!e->inf[I_RUNNING])
      break;
  }
  v->rew_out[i] = (float)(e->inf[I_SCORE] - score0);
  o[O_DEATH] = death;
  o[O_LEVEL_UP] = e->inf[I_LEVEL] > level0;
  /* lives is decremented at the end of the death sequence: a death onset
   * with lives == 1 is the last one. */
  if (death && e->inf[I_LIVES] <= 1)
    gameover = 1;
  if (!e->inf[I_RUNNING])
    gameover = 1;
  if (v->max_ep_ticks > 0 && e->ep_ticks >= v->max_ep_ticks)
    gameover = 1;
  done = gameover || (death && v->episodic_life);
  o[O_DONE] = done;
  o[O_GAMEOVER] = gameover;
  o[O_SCORE] = e->inf[I_SCORE];
  o[O_LIVES] = e->inf[I_LIVES];
  o[O_LEVEL] = e->inf[I_LEVEL];
  o[O_EP_TICKS] = e->ep_ticks;
  o[O_GAME_TICKS] = e->inf[I_TICKS];
  o[O_DIGX] = e->inf[I_X];
  o[O_DIGY] = e->inf[I_Y];
  o[O_LIFE_TICKS] = e->life_ticks;
  for (t = 0; t < I_NSRC; t++)
    o[O_SRC0 + t] = e->inf[I_SRC0 + t] - src0[t];

  if (gameover) {
    new_game(v, e);
  } else if (death) {
    /* skip the ~90 input-ignored ticks of the death sequence */
    if (!run_until_alive(e, 2000))
      new_game(v, e);
    else {
      if (v->episodic_life)
        e->ep_ticks = 0;
      e->life_ticks = 0;
      push_frame(v, e, 1);
    }
  } else {
    push_frame(v, e, 0);
  }
  write_obs(v, e, v->obs_out + (size_t)i * v->stack * frame_size(v));
}

static void do_range(struct vec *v, int lo, int hi)
{
  int i;
  for (i = lo; i < hi; i++) {
    if (v->op == 0)
      step_env(v, i);
    else {
      new_game(v, &v->envs[i]);
      write_obs(v, &v->envs[i],
                v->obs_out + (size_t)i * v->stack * frame_size(v));
    }
  }
}

struct worker_arg { struct vec *v; int id; };

static void *worker(void *p)
{
  struct worker_arg *a = p;
  struct vec *v = a->v;
  int gen = 0;
  for (;;) {
    pthread_mutex_lock(&v->mu);
    while (v->generation == gen && !v->quit)
      pthread_cond_wait(&v->cv_go, &v->mu);
    if (v->quit) {
      pthread_mutex_unlock(&v->mu);
      break;
    }
    gen = v->generation;
    pthread_mutex_unlock(&v->mu);
    {
      int per = (v->n + v->nthreads - 1) / v->nthreads;
      int lo = a->id * per, hi = lo + per;
      if (hi > v->n) hi = v->n;
      if (lo < hi) do_range(v, lo, hi);
    }
    pthread_mutex_lock(&v->mu);
    if (--v->pending == 0)
      pthread_cond_signal(&v->cv_done);
    pthread_mutex_unlock(&v->mu);
  }
  free(a);
  return NULL;
}

static void run_all(struct vec *v)
{
  if (v->nthreads <= 1) {
    do_range(v, 0, v->n);
    return;
  }
  pthread_mutex_lock(&v->mu);
  v->pending = v->nthreads;
  v->generation++;
  pthread_cond_broadcast(&v->cv_go);
  while (v->pending > 0)
    pthread_cond_wait(&v->cv_done, &v->mu);
  pthread_mutex_unlock(&v->mu);
}

int vec_out_n(void) { return O_N; }

/* paths: n library copies. Returns NULL on failure (message on stderr). */
struct vec *vec_create(int n, const char **paths, int nthreads, int skip,
                       int stack, int down, int rgb, int episodic_life,
                       int max_ep_ticks, int max_level, float start_prob,
                       int rng_mode, uint32_t seed)
{
  struct vec *v = calloc(1, sizeof(*v));
  int i;
  v->n = n;
  v->nthreads = nthreads < 1 ? 1 : nthreads;
  v->skip = skip < 1 ? 1 : skip;
  v->stack = stack < 1 ? 1 : stack;
  v->down = down < 1 ? 1 : down;
  v->rgb = rgb;
  v->C = rgb ? 3 : 1;
  v->H = 200 / v->down;
  v->W = 320 / v->down;
  v->episodic_life = episodic_life;
  v->max_ep_ticks = max_ep_ticks;
  v->max_level = max_level;
  v->start_prob = start_prob;
  v->rng_mode = rng_mode;
  v->envs = calloc(n, sizeof(struct env));
  for (i = 0; i < n; i++) {
    struct env *e = &v->envs[i];
    void *h = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
    if (h == NULL) {
      fprintf(stderr, "vec_create: %s\n", dlerror());
      return NULL;
    }
    e->reset = (reset_fn)dlsym(h, "dg_reset");
    e->tick = (tick_fn)dlsym(h, "dg_tick");
    e->screen = (screen_fn)dlsym(h, "dg_screen");
    e->info = (info_fn)dlsym(h, "dg_info");
    e->seed = seed * 1000003u + (uint32_t)i * 7919u + 1;
    e->frames = calloc((size_t)v->stack, frame_size(v));
  }
  pthread_mutex_init(&v->mu, NULL);
  pthread_cond_init(&v->cv_go, NULL);
  pthread_cond_init(&v->cv_done, NULL);
  if (v->nthreads > 1) {
    v->threads = calloc(v->nthreads, sizeof(pthread_t));
    for (i = 0; i < v->nthreads; i++) {
      struct worker_arg *a = malloc(sizeof(*a));
      a->v = v;
      a->id = i;
      pthread_create(&v->threads[i], NULL, worker, a);
    }
  }
  return v;
}

void vec_shape(struct vec *v, int32_t *shape)
{
  shape[0] = v->stack * v->C;
  shape[1] = v->H;
  shape[2] = v->W;
}

void vec_reset(struct vec *v, uint8_t *obs_out)
{
  v->op = 1;
  v->obs_out = obs_out;
  run_all(v);
}

void vec_step(struct vec *v, const int64_t *actions, uint8_t *obs_out,
              float *rew_out, int32_t *out)
{
  v->op = 0;
  v->actions = actions;
  v->obs_out = obs_out;
  v->rew_out = rew_out;
  v->out = out;
  run_all(v);
}

void vec_destroy(struct vec *v)
{
  int i;
  if (v->nthreads > 1) {
    pthread_mutex_lock(&v->mu);
    v->quit = 1;
    pthread_cond_broadcast(&v->cv_go);
    pthread_mutex_unlock(&v->mu);
    for (i = 0; i < v->nthreads; i++)
      pthread_join(v->threads[i], NULL);
    free(v->threads);
  }
  for (i = 0; i < v->n; i++)
    free(v->envs[i].frames);
  free(v->envs);
  free(v);
}
