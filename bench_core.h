/* On-board benchmark for the banditry early-warning edge models.
 * Platform files supply the three hooks below; everything else is portable C99. */
#ifndef BENCH_CORE_H
#define BENCH_CORE_H
#include <stdint.h>
uint32_t bench_cycles(void);            /* free-running CPU cycle counter */
uint32_t bench_cpu_hz(void);            /* core clock in Hz */
void     bench_print(const char *s);    /* write one line of text (UART, USB serial, stdout) */
void     bench_marker(int on);          /* drive a GPIO/LED high during the energy window (may be empty) */
int      bench_run(int energy_seconds); /* returns 0 if all self-tests pass */
#endif
