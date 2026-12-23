/* One headless Digger instance, steppable one game tick at a time.
 *
 * main.c and digger.c are compiled into this translation unit so their
 * file-static state (gamedat, alldead, digdat) is readable here. The game's
 * own loop (main.c game()) runs on a private ucontext stack; gethrt(), called
 * once per game tick from newframe(), switches back to the host. All state is
 * in this image's globals, so every loaded copy of the library is an
 * independent game (vec.c dlopens N copies).
 */

#define _XOPEN_SOURCE 600
#define _DARWIN_C_SOURCE
#include <ucontext.h>
#include <stdlib.h>
#include <string.h>

#define main digger_orig_main
#include "main.c"
#undef main

#include <dlfcn.h>
#include <mach-o/getsect.h>
#include "headless.h"

#define CO_STACK (128 * 1024)

static ucontext_t host_ctx, game_ctx;
/* In __DATA (not malloc'd) so that dg_save captures the suspended game. */
static char co_stack[CO_STACK] __attribute__((aligned(16)));
static int co_running;      /* game() has not returned */
static uint32_t life_seed;  /* xorshift state for per-life randv */
static int rng_mode = 1;    /* 0: original randv=0 every life (deterministic) */
static uint32_t ticks;      /* game ticks since reset */

void hl_yield(void)
{
  ticks++;
  swapcontext(&game_ctx, &host_ctx);
}

static uint32_t xs32(void)
{
  uint32_t x = life_seed ? life_seed : 0x9e3779b9u;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  return life_seed = x;
}

void hl_on_life_start(void)
{
  if (rng_mode)
    dgstate.randv = (int32_t)xs32();
}

static void co_main(void)
{
  recinit();
  game();
  co_running = 0;
  for (;;)
    swapcontext(&game_ctx, &host_ctx);
}

static int inited;

/* ------------------------------------------------------------ DRF playback
 * A Digger Remastered recording (.drf): a header (version, mode, bonus
 * score, the 8 level maps), then per life the randv it started with and
 * run-length coded per-tick directions (s r u l d, upper case = fire).
 * As record.c's openplay/playgetdir/playgetrand, from a memory buffer. */

bool playing = false, kludge = false;
static char *pl_buf, *pl_p;
static int pl_left;
static char pl_d;
static int pl_last = -2;            /* last replayed: dir | 0x100 if fire */
static int8_t def_leveldat[8][MHEIGHT][MWIDTH + 1];
static uint16_t def_bonusscore;

static void pl_makedir(int16_t *dir, bool *fire, char d)
{
  *fire = d >= 'A' && d <= 'Z';
  if (*fire)
    d -= 'A' - 'a';
  switch (d) {
    case 's': *dir = DIR_NONE; break;
    case 'r': *dir = DIR_RIGHT; break;
    case 'u': *dir = DIR_UP; break;
    case 'l': *dir = DIR_LEFT; break;
    case 'd': *dir = DIR_DOWN; break;
  }
  pl_last = (*dir & 0xff) | (*fire ? 0x100 : 0);
}

static int pl_keys;                 /* 1: input from keys, recording only
                                       supplies randv (alignment check) */

void playgetdir(int16_t *dir, bool *fire)
{
  if (pl_keys) {
    int16_t d0 = *dir;
    bool f0 = *fire;
    pl_keys = 0;
    playgetdir(dir, fire);
    pl_keys = 1;
    *dir = d0;
    *fire = f0;
    return;
  }
  if (pl_left > 0) {
    pl_makedir(dir, fire, pl_d);
    pl_left--;
    return;
  }
  if (*pl_p == 'E' || *pl_p == 'e' || *pl_p == 0) {
    escape = true;
    return;
  }
  pl_d = *(pl_p++);
  while (*pl_p >= '0' && *pl_p <= '9')
    pl_left = pl_left * 10 + (*(pl_p++) - '0');
  pl_makedir(dir, fire, pl_d);
  if (pl_left > 0)
    pl_left--;
}

void playskipeol(void) { pl_p += 3; }

uint32_t playgetrand(void)
{
  uint32_t r = 0;
  int i;
  char c;
  if (*pl_p == '*')
    pl_p += 4;
  for (i = 0; i < 8; i++) {
    c = *(pl_p++);
    if (c >= '0' && c <= '9') r |= (uint32_t)(c - '0') << ((7 - i) << 2);
    if (c >= 'A' && c <= 'F') r |= (uint32_t)(c - 'A' + 10) << ((7 - i) << 2);
    if (c >= 'a' && c <= 'f') r |= (uint32_t)(c - 'a' + 10) << ((7 - i) << 2);
  }
  return r;
}

/* Input the recording will supply at its next read, as dg_play_last
 * codes it; -2 at the end or where the next item is not an input. */
int dg_play_peek(void)
{
  int16_t dir = DIR_NONE;
  bool fire;
  char c = pl_left > 0 ? pl_d : *pl_p;
  if (!strchr("srulSRULdD", c) || c == 0)
    return -2;
  int keep = pl_last;
  pl_makedir(&dir, &fire, c);
  int v = pl_last;
  pl_last = keep;
  return v;
}

void dg_play_keys(int on) { pl_keys = on; }

/* Last direction the recording supplied: DIR_* (-1 none) in the low byte
 * (as int8), 0x100 if fire; -2 before any. */
int dg_play_last(void) { return pl_last; }

static const char *pl_line(const char *p, const char *end, char *buf, int n)
{
  int i = 0;
  while (p < end && *p != '\n') {
    if (*p != '\r' && i < n - 1)
      buf[i++] = *p;
    p++;
  }
  buf[i] = 0;
  return p < end ? p + 1 : p;
}

static void global_init(void)
{
  dgstate.ftime = 80000;
  dgstate.gtime = 120;
  dgstate.gauntlet = false;
  dgstate.diggers = 1;
  dgstate.nplayers = 1;
  dgstate.netsim = false;
  dgstate.unlimlives = false;
  dgstate.startlev = 1;
  dgstate.levfflag = false;
  maininit();
  memcpy(def_leveldat, dgstate.leveldat, sizeof(def_leveldat));
  def_bonusscore = bonusscore;
  inited = 1;
}

static void start_game(void)
{
  escape = false;
  hl_keys = 0;
  ticks = 0;
  /* Abandon any previous game() mid-flight: its stack is reused. */
  getcontext(&game_ctx);
  game_ctx.uc_stack.ss_sp = co_stack;
  game_ctx.uc_stack.ss_size = CO_STACK;
  game_ctx.uc_link = NULL;
  makecontext(&game_ctx, co_main, 0);
  co_running = 1;
  /* Run to the first gameplay tick. */
  swapcontext(&host_ctx, &game_ctx);
}

/* Replay a single-player .drf held in memory. Returns 0, or -1 if the
 * file is not one (multi-digger, two players and gauntlet are refused).
 * Then dg_tick (keys ignored) steps it; dg_play_last gives each tick's
 * recorded input. The game ends when the recording does. */
int dg_play(const char *data, int len)
{
  const char *p = data, *end = data + len;
  char buf[96];
  int n, y, x, i;
  if (!inited)
    global_init();
  p = pl_line(p, end, buf, sizeof buf);
  if (strncmp(buf, "DRF", 3))
    return -1;
  p = pl_line(p, end, buf, sizeof buf);
  kludge = strlen(buf) > 7 && atol(buf + 7) <= 19981125l;
  p = pl_line(p, end, buf, sizeof buf);
  if (buf[0] != '1')
    return -1;
  dgstate.startlev = buf[1] == 'I' ? atoi(buf + 2) : 1;
  p = pl_line(p, end, buf, sizeof buf);
  bonusscore = atoi(buf);
  for (n = 0; n < 8; n++)
    for (y = 0; y < MHEIGHT; y++) {
      memset(buf, ' ', 15);
      p = pl_line(p, end, buf, sizeof buf);
      for (x = 0; x < MWIDTH; x++)
        dgstate.leveldat[n][y][x] = buf[x] ? buf[x] : ' ';
    }
  free(pl_buf);
  pl_buf = malloc(end - p + 1);
  for (i = 0; p < end; p++)
    if (*p >= ' ')
      pl_buf[i++] = *p;
  pl_buf[i] = 0;
  pl_p = pl_buf;
  pl_left = 0;
  pl_last = -2;
  playing = true;
  rng_mode = 0;
  start_game();
  return 0;
}

/* Bits: 1 the recording plays with the pre-1998 monster bug (kludge), 2 its
 * level maps or bonus score differ from the game's own. */
int dg_play_flags(void)
{
  return (kludge ? 1 : 0) |
         (memcmp(dgstate.leveldat, def_leveldat, sizeof def_leveldat) ||
          bonusscore != def_bonusscore ? 2 : 0);
}

/* Hand a replayed game over to live input: keys drive the digger from the
 * next tick, and later lives get randv from `seed` as in dg_reset. */
void dg_play_stop(uint32_t seed)
{
  playing = false;
  rng_mode = 1;
  life_seed = seed;
}

/* Start a new game. rng: 0 = original (randv = 0 at every life start, so a
 * fixed action sequence replays exactly), otherwise seed for per-life randv. */
int dg_reset(int startlev, uint32_t seed, int rng)
{
  if (!inited)
    global_init();
  dgstate.startlev = startlev < 1 ? 1 : startlev;
  rng_mode = rng;
  life_seed = seed * 2654435761u + 1;
  if (playing) {               /* back from a replay: default levels */
    playing = kludge = false;
    memcpy(dgstate.leveldat, def_leveldat, sizeof(def_leveldat));
    bonusscore = def_bonusscore;
  }
  start_game();
  return 0;
}

/* One game tick with keys (INPUT_CTRL_* bits) held. */
void dg_tick(uint8_t keys)
{
  hl_keys = keys;
  if (co_running)
    swapcontext(&host_ctx, &game_ctx);
}

const uint8_t *dg_screen(void) { return hl_screen; }

/* Fields for the host, see DG_* in digger_native.py. */
enum {
  I_SCORE, I_LIVES, I_LEVEL, I_LEVDONE, I_ALIVE, I_DEATHSTAGE, I_X, I_Y,
  I_H, I_V, I_EMERALDS, I_TICKS, I_RUNNING, I_PALETTE, I_INTEN, I_DEAD,
  I_BONUSMODE, I_RECHARGE, I_SRC0, I_N = I_SRC0 + HL_NSRC
};

int dg_info_len(void) { return I_N; }

void dg_info(int32_t *out)
{
  out[I_SCORE] = gettscore(0);
  out[I_LIVES] = getlives(0);
  out[I_LEVEL] = gamedat[0].level;
  out[I_LEVDONE] = gamedat[0].levdone;
  hl_digger_info(out + I_ALIVE, out + I_DEATHSTAGE, out + I_X, out + I_Y,
                 out + I_H, out + I_V, out + I_DEAD, out + I_RECHARGE);
  out[I_EMERALDS] = countem();
  out[I_TICKS] = ticks;
  out[I_RUNNING] = co_running;
  out[I_PALETTE] = hl_palette;
  out[I_INTEN] = hl_intensity;
  out[I_BONUSMODE] = bonusmode;
  memcpy(out + I_SRC0, hl_src, sizeof(hl_src));
}

/* Full symbolic state for the heuristic teacher (tools/game_state.py
 * GameState), see DG_STATE_* in digger_native.py:
 *   [0:8]     digger x, y, dir, alive, deathstage, recharge, notfiring, lives
 *   [8:158]   emeralds; [158:161] bonusvisible, bonusmode, bonustimeleft
 *   [161:163] level, levdone
 *   [163:313] field (bit 0x2000 = not dug through)
 *   [313:347] monsters 6 x (present, x, y, dir, nobbin), spawn counters x3,
 *             unbonusflag
 *   [347:382] bags 7 x (exist, x, y, dir, gt) */
void hl_digger_state(int32_t *out);
void hl_monster_state(int32_t *out);
void hl_bag_state(int32_t *out);
extern int16_t field[MSIZE];

int dg_state_len(void) { return 382; }

void dg_state(int32_t *out)
{
  int i;
  hl_digger_state(out);
  out[161] = gamedat[0].level;
  out[162] = gamedat[0].levdone;
  for (i = 0; i < MSIZE; i++)
    out[163 + i] = field[i];
  hl_monster_state(out + 313);
  hl_bag_state(out + 347);
}

/* ------------------------------------------------------------ snapshots
 *
 * Everything the game owns is in this image's __DATA segment: globals, the
 * screen, the heap arena (platform.c) and the suspended coroutine's stack
 * and context. A snapshot is a copy of that segment. Restores are only
 * valid into the same loaded copy (it holds absolute pointers), which is
 * all a search worker needs. host_ctx belongs to the caller and is kept. */

static uint8_t *seg_base;
static unsigned long seg_len;

static void seg_init(void)
{
  Dl_info di;
  if (seg_base != NULL)
    return;
  dladdr((void *)dg_reset, &di);
  seg_base = getsegmentdata((const struct mach_header_64 *)di.dli_fbase,
                            "__DATA", &seg_len);
}

size_t dg_snapshot_size(void)
{
  seg_init();
  return seg_len;
}

void dg_save(void *buf)
{
  seg_init();
  memcpy(buf, seg_base, seg_len);
}

void dg_load(const void *buf)
{
  ucontext_t keep = host_ctx;
  uint8_t *base = seg_base;
  unsigned long len = seg_len;
  memcpy(base, buf, len);
  host_ctx = keep;
}
