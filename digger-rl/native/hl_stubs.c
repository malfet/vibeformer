/* No-op network play, logging and debug hooks for the headless build. */
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "netsim_stubs.c"

uint32_t debug_hash_mix(uint32_t h, uint32_t v)
{
  h ^= v + 0x9e3779b9U + (h << 6) + (h >> 2);
  return h;
}
void netsim_trace_state(const char *phase, bool levdone, bool alldead,
                        int penalty) {}
void netsim_friends_save(void) {}
size_t netsim_friend_count(void) { return 0; }
size_t netsim_friend_selected(void) { return 0; }
bool netsim_friend_get(size_t index, char *namebuf, size_t namebuf_len,
                       unsigned int *games_playedp) { return false; }
void netsim_friend_move(int delta) {}
void digger_log_printf(const char *fmt, ...) {}
void strupr(char *s) { for (; *s; s++) *s = toupper((unsigned char)*s); }
bool initsounddevice(void) { return true; }
bool setsounddevice(uint16_t samprate, uint16_t bufsize) { return true; }
void pausesounddevice(bool p) {}
