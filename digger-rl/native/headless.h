#ifndef HEADLESS_H
#define HEADLESS_H
#include <stdint.h>

void hl_yield(void);          /* platform.c gethrt() -> back to the host */
void hl_on_life_start(void);  /* platform.c recputrand() -> reseed randv */
extern uint8_t hl_keys;
extern uint8_t hl_screen[640 * 400];
void hl_digger_info(int32_t *alive, int32_t *stage, int32_t *x, int32_t *y,
                    int32_t *h, int32_t *v, int32_t *dead, int32_t *recharge);
#include <stddef.h>
void *hl_malloc(size_t n);
void hl_free(void *p);
extern int hl_palette, hl_intensity;
/* scores_acc.c: cumulative points by scoring source */
enum { HL_SRC_EMERALD, HL_SRC_OCTAVE, HL_SRC_GOLD, HL_SRC_KILL, HL_SRC_EATM,
       HL_SRC_CHERRY, HL_NSRC };
extern int32_t hl_src[HL_NSRC];

#endif
