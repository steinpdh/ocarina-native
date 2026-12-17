// the loader's module table (loader.c), which crash.c's report walks: the unit test has no modules
#include "../dm.h"
module_t *g_mod;
int g_nmod;
module_t *module_of(const void *p) { (void)p; return 0; }
uint64_t guest_clock_hold_end(void) { return 0; }   // the background hold (hle_os.c): never held here
