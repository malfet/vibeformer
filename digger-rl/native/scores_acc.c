/* scores.c with each scoring call also counted by source, for per-source
 * rewards (HRA-style value heads). hl_src[] is cumulative points per source
 * since the library was loaded; vec.c reports per-step differences. It is in
 * __DATA, so dg_save/dg_load keep it consistent with the score. */
#define scorekill hl_orig_scorekill
#define scorekill2 hl_orig_scorekill2
#define scoreemerald hl_orig_scoreemerald
#define scoreoctave hl_orig_scoreoctave
#define scoregold hl_orig_scoregold
#define scorebonus hl_orig_scorebonus
#define scoreeatm hl_orig_scoreeatm
#include "scores.c"
#undef scorekill
#undef scorekill2
#undef scoreemerald
#undef scoreoctave
#undef scoregold
#undef scorebonus
#undef scoreeatm
#include "headless.h"

int32_t hl_src[HL_NSRC];

void scorekill(struct digger_draw_api *ddap, int n)
{ hl_src[HL_SRC_KILL] += 250; hl_orig_scorekill(ddap, n); }
void scorekill2(struct digger_draw_api *ddap)
{ hl_src[HL_SRC_KILL] += 250; hl_orig_scorekill2(ddap); }
void scoreemerald(struct digger_draw_api *ddap, int n)
{ hl_src[HL_SRC_EMERALD] += 25; hl_orig_scoreemerald(ddap, n); }
void scoreoctave(struct digger_draw_api *ddap, int n)
{ hl_src[HL_SRC_OCTAVE] += 250; hl_orig_scoreoctave(ddap, n); }
void scoregold(struct digger_draw_api *ddap, int n)
{ hl_src[HL_SRC_GOLD] += 500; hl_orig_scoregold(ddap, n); }
void scorebonus(struct digger_draw_api *ddap, int n)
{ hl_src[HL_SRC_CHERRY] += 1000; hl_orig_scorebonus(ddap, n); }
void scoreeatm(struct digger_draw_api *ddap, int n, int msc)
{ hl_src[HL_SRC_EATM] += msc * 200; hl_orig_scoreeatm(ddap, n, msc); }
