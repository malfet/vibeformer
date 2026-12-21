/* monster.c plus read access to its file-static state (see core.c). */
#include "monster.c"

/* 6 x (present, x, y, dir, nobbin) then nextmonster, totalmonsters,
 * maxmononscr, unbonusflag. */
void hl_monster_state(int32_t *out)
{
  int i;
  for (i = 0; i < MONSTERS; i++) {
    int32_t *o = out + i * 5;
    struct obj_position pos = {0, 0, 0};
    o[0] = 0;
    if (mondat[i].flag && mondat[i].mop != NULL &&
        CALL_METHOD(mondat[i].mop, isalive)) {
      CALL_METHOD(mondat[i].mop, getpos, &pos);
      o[0] = 1;
    }
    o[1] = pos.x;
    o[2] = pos.y;
    o[3] = pos.dir;
    o[4] = (mondat[i].mop != NULL) ? ISNOB(mondat[i].mop) : 0;
  }
  out[30] = nextmonster;
  out[31] = totalmonsters;
  out[32] = maxmononscr;
  out[33] = unbonusflag;
}
