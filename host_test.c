/* Host build to check the kit before flashing:  gcc -O2 -o host_test host_test.c bench_core.c score_xgb.c score_hurdle.c -lm */
#include <stdio.h>
#include <time.h>
#include "bench_core.h"
uint32_t bench_cycles(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint32_t)(t.tv_sec * 1000000000ull + t.tv_nsec); }
uint32_t bench_cpu_hz(void) { return 1000000000u; }   /* "cycles" are nanoseconds on the host */
void bench_print(const char *s) { puts(s); }
void bench_marker(int on) { (void)on; }
int main(void) { return bench_run(0); }
