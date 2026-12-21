/* bags.c plus read access to its file-static state (see core.c). */
#include "bags.c"

/* 7 x (exist, x, y, dir, gt) */
void hl_bag_state(int32_t *out)
{
  int i;
  for (i = 0; i < BAGS; i++) {
    int32_t *o = out + i * 5;
    o[0] = bagdat[i].exist;
    o[1] = bagdat[i].x;
    o[2] = bagdat[i].y;
    o[3] = bagdat[i].dir;
    o[4] = bagdat[i].gt;
  }
}
