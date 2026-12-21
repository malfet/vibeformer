/* Headless platform layer for Digger Remastered (~/git/sobomax/digger).
 *
 * Replaces sdl_vid.c / sdl_kbd.c / sdl_timer.c / sdl_snd.c / sound*.c /
 * record.c / netsim*.c with:
 *   - video: a 640x400 8-bit indexed framebuffer, same 2x layout as sdl_vid.c
 *     (vgagetpix drives bullet and bag collisions, so drawing is game logic
 *     and must stay byte-compatible);
 *   - keyboard: keys held as a bitmask set by the host before each tick;
 *   - timer: gethrt() is the yield point back to the host (core.c), one call
 *     per game tick;
 *   - sound, recording, network play: no-ops.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

#include "def.h"
#include "hardware.h"
#include "input.h"
#include "alpha.h"
#include "title_gz.h"
#include "sound.h"
#include "record.h"
#include "game.h"

#include "headless.h"

/* ---------------------------------------------------------------- arena */

/* All game heap allocations (monster objects, sprite backgrounds) come from
 * this arena, which lives in the library's own __DATA segment: a snapshot
 * of that segment (core.c dg_save) then captures the heap too. First fit
 * with boundary headers; the game holds a few dozen small blocks. */
#define ARENA_SIZE (192 * 1024)
#define ARENA_ALIGN 16
struct blk { uint32_t size; uint32_t used; uint8_t pad[8]; }; /* 16 bytes */
static uint8_t arena[ARENA_SIZE] __attribute__((aligned(ARENA_ALIGN)));
static int arena_ready;

static void arena_init(void)
{
  struct blk *b = (struct blk *)arena;
  b->size = ARENA_SIZE - sizeof(struct blk);
  b->used = 0;
  arena_ready = 1;
}

void *hl_malloc(size_t n)
{
  uint8_t *p = arena;
  n = (n + ARENA_ALIGN - 1) & ~(size_t)(ARENA_ALIGN - 1);
  if (!arena_ready)
    arena_init();
  while (p < arena + ARENA_SIZE) {
    struct blk *b = (struct blk *)p;
    if (!b->used) {
      /* coalesce following free blocks */
      for (;;) {
        uint8_t *q = p + sizeof(struct blk) + b->size;
        struct blk *nb = (struct blk *)q;
        if (q >= arena + ARENA_SIZE || nb->used)
          break;
        b->size += sizeof(struct blk) + nb->size;
      }
      if (b->size >= n) {
        if (b->size >= n + sizeof(struct blk) + ARENA_ALIGN) {
          struct blk *nb = (struct blk *)(p + sizeof(struct blk) + n);
          nb->size = b->size - n - sizeof(struct blk);
          nb->used = 0;
          b->size = n;
        }
        b->used = 1;
        return p + sizeof(struct blk);
      }
    }
    p += sizeof(struct blk) + b->size;
  }
  fprintf(stderr, "hl_malloc: arena exhausted (%zu bytes)\n", n);
  abort();
}

void hl_free(void *ptr)
{
  if (ptr != NULL)
    ((struct blk *)((uint8_t *)ptr - sizeof(struct blk)))->used = 0;
}

/* ---------------------------------------------------------------- video */

#define SCREEN_WIDTH 640
#define SCREEN_HEIGHT 400
#define virt2scrx(x) ((x) * 2)
#define virt2scry(y) ((y) * 2)
#define virt2scrw(w) ((w) * 8)
#define virt2scrh(h) ((h) * 2)

uint8_t hl_screen[SCREEN_WIDTH * SCREEN_HEIGHT];
int hl_palette = 0;   /* 0/1 */
int hl_intensity = 0; /* bonus mode flashes */

struct hl_surf {
  int w, h;
  uint8_t *px;
};

extern const uint8_t *vgatable[];

static struct hl_surf *sprite_cache[256];
static struct hl_surf *alpha_cache[256];

static struct hl_surf *
ch2bmap(struct hl_surf **cache, const uint8_t *const *table, uint8_t sprite,
        int16_t w, int16_t h)
{
  struct hl_surf *s = cache[sprite];
  if (s != NULL)
    return s;
  s = hl_malloc(sizeof(*s));
  s->w = virt2scrw(w);
  s->h = virt2scrh(h);
  s->px = (uint8_t *)table[sprite];
  cache[sprite] = s;
  return s;
}

static void
blit_to_screen(const struct hl_surf *s, int x0, int y0)
{
  int y, w = s->w;
  if (x0 + w > SCREEN_WIDTH)
    w = SCREEN_WIDTH - x0;
  for (y = 0; y < s->h; y++) {
    int sy = y0 + y;
    if (sy < 0 || sy >= SCREEN_HEIGHT)
      continue;
    memcpy(hl_screen + sy * SCREEN_WIDTH + x0, s->px + y * s->w, w);
  }
}

void vgainit(void) { memset(hl_screen, 0, sizeof(hl_screen)); }
void vgaclear(void) { memset(hl_screen, 0, sizeof(hl_screen)); }
void vgainten(int16_t inten) { hl_intensity = inten; }
void vgapal(int16_t pal) { hl_palette = pal; hl_intensity = 0; }
void doscreenupdate(bool wait_for_present) { (void)wait_for_present; }
void switchmode(void) {}
void graphicsoff(void) {}
void gretrace(void) {}
void savescreen(void) {}

void vgaputi(int16_t x, int16_t y, uint8_t *p, int16_t w, int16_t h)
{
  struct hl_surf *tmp;
  (void)w; (void)h;
  memcpy(&tmp, p, sizeof(tmp));
  if (tmp != NULL)
    blit_to_screen(tmp, virt2scrx(x), virt2scry(y));
}

void vgageti(int16_t x, int16_t y, uint8_t *p, int16_t w, int16_t h)
{
  struct hl_surf *tmp;
  int sx = virt2scrx(x), sy = virt2scry(y), sw = virt2scrw(w),
      sh = virt2scrh(h), r;

  memcpy(&tmp, p, sizeof(tmp));
  if (tmp == NULL || tmp->w != sw || tmp->h != sh) {
    if (tmp != NULL) {
      hl_free(tmp->px);
      hl_free(tmp);
    }
    tmp = hl_malloc(sizeof(*tmp));
    tmp->w = sw;
    tmp->h = sh;
    tmp->px = hl_malloc(sw * sh);
  }
  for (r = 0; r < sh; r++) {
    int yy = sy + r, cw = sw;
    if (yy >= SCREEN_HEIGHT) {
      memset(tmp->px + r * sw, 0, sw);
      continue;
    }
    if (sx + cw > SCREEN_WIDTH)
      cw = SCREEN_WIDTH - sx;
    memcpy(tmp->px + r * sw, hl_screen + yy * SCREEN_WIDTH + sx, cw);
    if (cw < sw)
      memset(tmp->px + r * sw + cw, 0, sw - cw);
  }
  memcpy(p, &tmp, sizeof(tmp));
}

int16_t vgagetpix(int16_t x, int16_t y)
{
  int xi, yi, rval = 0;
  const uint8_t *base;

  if ((x > 319) || (y > 199))
    return 0xff;
  base = hl_screen + virt2scry(y) * SCREEN_WIDTH + virt2scrx(x);
  for (yi = 0; yi < 2; yi++)
    for (xi = 0; xi < 8; xi++)
      if (base[yi * SCREEN_WIDTH + xi])
        rval |= 0x80 >> xi;
  return rval & 0xee;
}

void vgaputim(int16_t x, int16_t y, int16_t ch, int16_t w, int16_t h)
{
  struct hl_surf *spr = ch2bmap(sprite_cache, vgatable, ch * 2, w, h);
  struct hl_surf *mask = ch2bmap(sprite_cache, vgatable, ch * 2 + 1, w, h);
  int sx = virt2scrx(x), sy = virt2scry(y), r, c;

  for (r = 0; r < spr->h; r++) {
    int yy = sy + r;
    if (yy >= SCREEN_HEIGHT)
      break;
    uint8_t *dst = hl_screen + yy * SCREEN_WIDTH + sx;
    const uint8_t *sp = spr->px + r * spr->w, *mp = mask->px + r * spr->w;
    for (c = 0; c < spr->w && sx + c < SCREEN_WIDTH; c++)
      if (sp[c] != 0xff)
        dst[c] = (dst[c] & mp[c]) | sp[c];
  }
}

void vgawrite(int16_t x, int16_t y, int16_t ch, int16_t c)
{
  struct hl_surf *tmp, cp;
  uint8_t copy[24 * 24];
  int i, size;

  if (!isvalchar(ch))
    return;
  tmp = ch2bmap(alpha_cache, ascii2vga, ch - 32, 3, 12);
  size = tmp->w * tmp->h;
  memcpy(copy, tmp->px, size);
  for (i = 0; i < size; i++) {
    uint8_t color = copy[i];
    if (color == 10) {
      if (c == 2) color = 12;
      else if (c == 3) color = 14;
    } else if (color == 12) {
      if (c == 1) color = 2;
      else if (c == 2) color = 4;
      else if (c == 3) color = 6;
    }
    copy[i] = color;
  }
  cp.w = tmp->w;
  cp.h = tmp->h;
  cp.px = copy;
  blit_to_screen(&cp, virt2scrx(x), virt2scry(y));
}

void vgatitle(void) {}
void gettitle(unsigned char *p) { (void)p; }

void cgainit(void) {}
void cgaclear(void) {}
void cgatitle(void) {}
void cgawrite(int16_t x, int16_t y, int16_t ch, int16_t c) {}
void cgaputim(int16_t x, int16_t y, int16_t ch, int16_t w, int16_t h) {}
void cgageti(int16_t x, int16_t y, uint8_t *p, int16_t w, int16_t h) {}
void cgaputi(int16_t x, int16_t y, uint8_t *p, int16_t w, int16_t h) {}
void cgapal(int16_t pal) {}
void cgainten(int16_t inten) {}
int16_t cgagetpix(int16_t x, int16_t y) { return 0; }

/* ------------------------------------------------------------- keyboard */

/* Arbitrary scancodes: only identity matters. */
enum { K_RIGHT = 1, K_UP, K_LEFT, K_DOWN, K_FIRE };

int keycodes[NKEYS][5] = {
  {K_RIGHT, -2, -2, -2, -2}, {K_UP, -2, -2, -2, -2},
  {K_LEFT, -2, -2, -2, -2},  {K_DOWN, -2, -2, -2, -2},
  {K_FIRE, -2, -2, -2, -2},  {100, -2, -2, -2, -2},
  {101, -2, -2, -2, -2},     {102, -2, -2, -2, -2},
  {103, -2, -2, -2, -2},     {104, -2, -2, -2, -2},
  {105, -2, -2, -2, -2},     {106, -2, -2, -2, -2},
  {107, -2, -2, -2, -2},     {108, -2, -2, -2, -2},
  {109, -2, -2, -2, -2},     {110, -2, -2, -2, -2},
  {111, -2, -2, -2, -2},     {112, -2, -2, -2, -2},
  {113, -2, -2, -2, -2},
};

uint8_t hl_keys = 0; /* INPUT_CTRL_* bits held this tick */

bool kbd_async_key_state(int key)
{
  switch (key) {
    case K_RIGHT: return (hl_keys & INPUT_CTRL_RIGHT) != 0;
    case K_UP: return (hl_keys & INPUT_CTRL_UP) != 0;
    case K_LEFT: return (hl_keys & INPUT_CTRL_LEFT) != 0;
    case K_DOWN: return (hl_keys & INPUT_CTRL_DOWN) != 0;
    case K_FIRE: return (hl_keys & INPUT_CTRL_FIRE) != 0;
  }
  return false;
}

void initkeyb(void) {}
void restorekeyb(void) {}
bool kbhit(void) { return false; }
int16_t getkey(bool scancode)
{
  (void)scancode;
  for (;;)
    gethrt(true, 1); /* never returns a key; host abandons the game */
}

/* ---------------------------------------------------------------- timer */

void inittimer(void) {}
int32_t getkips(void) { return 1; }
void gethrt(bool minsleep, int mult)
{
  (void)minsleep; (void)mult;
  hl_yield();
}
void olddelay(int16_t t) { (void)t; }
void s0soundoff(void) {}
void s0setspkrt2(void) {}
void s0settimer0(uint16_t t0v) {}
void s0settimer2(uint16_t t0v, bool mode) {}
void s0timer0(uint16_t t0v) {}
void s0timer2(uint16_t t0v, bool mode) {}
void s0soundinitglob(void) {}
void s0soundkillglob(void) {}

/* ---------------------------------------------------------------- sound */

/* musicflag decides the tombstone wait (60 vs 10 ticks); DOSBox ran with
 * music on. */
_Atomic bool soundflag = false, musicflag = true;
int16_t volume = 1, timerrate = 0x7d0, spkrmode = 0, pulsewidth = 1;
static void nop(void) {}
static void nop_u16(uint16_t v) { (void)v; }
static void nop_u16b(uint16_t v, bool b) { (void)v; (void)b; }
void (*setupsound)(void) = nop;
void (*killsound)(void) = nop;
void (*soundoff)(void) = nop;
void (*setspkrt2)(void) = nop;
void (*timer0)(uint16_t) = nop_u16;
void (*timer2)(uint16_t, bool) = nop_u16b;
void (*soundkillglob)(void) = nop;

void initsound(void) {}
void soundpreinit(void) {}
void soundstop(void) {}
uint16_t musicwithack(int16_t m, double d) { (void)m; (void)d; return 0; }
void music(int16_t m, double d) { (void)m; (void)d; }
void musicoff(void) {}
void soundlevdone(void) {}
void sound1up(void) {}
void soundwakeup(void) {}
void soundpause(void) {}
void soundpauseoff(void) {}
void setsoundt2(void) {}
void soundbonus(void) {}
void soundbonusoff(void) {}
void soundfire(int n) {}
void soundexplode(int n) {}
void soundfireoff(int n) {}
void soundem(void) {}
void soundemerald(int emn) {}
void soundeatm(void) {}
void soundddie(void) {}
void soundwobble(void) {}
void soundwobbleoff(void) {}
void soundfall(void) {}
void soundfalloff(void) {}
void soundbreak(void) {}
void soundgold(void) {}
void togglesound(void) {}
void togglemusic(void) {}
void soundint(void) {}
bool soundackready(uint16_t ack_id) { (void)ack_id; return true; }
void soundinitglob(int bufsize, int samprate) {}
void s1setupsound(void) {}
void s1killsound(void) {}
void s1soundoff(void) {}
void s1setspkrt2(void) {}
void s1timer0(uint16_t t0v) {}
void s1timer2(uint16_t t2v, bool mode) {}

/* ------------------------------------------------------------ recording */

bool playing = false, savedrf = false, gotname = false, gotgame = false,
     drfvalid = true, kludge = false;
void openplay(char *name) {}
void recstart(void) {}
void playgetdir(int16_t *dir, bool *fire) {}
void recputdir(int16_t dir, bool fire) {}
void recinit(void) {}
void recsavedrf(void) {}
void playskipeol(void) {}
uint32_t playgetrand(void) { return 0; }
void recputinit(char *init) {}
void recputeol(void) {}
void recputeog(void) {}
void recname(char *name) {}
/* Called right after game() sets randv = 0 at the start of each life. */
void recputrand(uint32_t randv) { (void)randv; hl_on_life_start(); }
