/* digger.c plus read access to its file-static digdat (see core.c). */
#include "digger.c"
#include "headless.h"

void hl_digger_info(int32_t *alive, int32_t *stage, int32_t *x, int32_t *y,
                    int32_t *h, int32_t *v, int32_t *dead, int32_t *recharge)
{
  int n = dgstate.curplayer;
  *alive = digdat[n].dob.alive;
  *stage = digdat[n].deathstage;
  *x = digdat[n].dob.x;
  *y = digdat[n].dob.y;
  *h = digdat[n].h;
  *v = digdat[n].v;
  *dead = digdat[n].dead;
  *recharge = digdat[n].rechargetime;
}

/* digger: x, y, dir, alive, deathstage, recharge, notfiring, lives;
 * emfield (150, nonzero = emerald); bonusvisible, bonusmode, bonustimeleft */
void hl_digger_state(int32_t *out)
{
  int n = dgstate.curplayer, i;
  out[0] = digdat[n].dob.x;
  out[1] = digdat[n].dob.y;
  out[2] = digdat[n].dob.dir;
  out[3] = digdat[n].dob.alive;
  out[4] = digdat[n].deathstage;
  out[5] = digdat[n].rechargetime;
  out[6] = digdat[n].notfiring;
  out[7] = digdat[n].lives;
  for (i = 0; i < MSIZE; i++)
    out[8 + i] = (emfield[i] & emmask) != 0;
  out[8 + MSIZE] = bonusvisible;
  out[9 + MSIZE] = bonusmode;
  out[10 + MSIZE] = bonustimeleft;
}
