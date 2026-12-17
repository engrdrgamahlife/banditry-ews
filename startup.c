/* Minimal bare-metal start-up for QEMU mps2-an386 (Cortex-M4F): functional check only, no timing. */
#include <stdint.h>
#include <stdio.h>
#include "../bench_core.h"
extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;
extern void initialise_monitor_handles(void);
extern void __libc_init_array(void);
int main(void);
void Reset_Handler(void) {
  uint32_t *s = &_sidata, *d = &_sdata; while (d < &_edata) *d++ = *s++;
  for (d = &_sbss; d < &_ebss; ) *d++ = 0;
  *(volatile uint32_t *)0xE000ED88 |= (0xFu << 20);        /* enable the FPU (CPACR CP10/CP11) */
  __asm volatile ("dsb\n isb");
  main();
  while (1) { }
}
void Default_Handler(void) { while (1) { } }
__attribute__((section(".isr_vector"))) const void *vectors[16] = {
  &_estack, Reset_Handler, Default_Handler, Default_Handler, Default_Handler, Default_Handler, Default_Handler,
  0, 0, 0, 0, Default_Handler, Default_Handler, 0, Default_Handler, Default_Handler };
/* SysTick on the 25 MHz system clock, extended to 32 bits in software. Run QEMU with -icount shift=0 so that
   virtual time advances 1 ns per executed instruction: then 1 tick = 40 instructions. */
#define SYST_CSR (*(volatile uint32_t *)0xE000E010)
#define SYST_RVR (*(volatile uint32_t *)0xE000E014)
#define SYST_CVR (*(volatile uint32_t *)0xE000E018)
static uint32_t last_v, hi;
uint32_t bench_cycles(void) {
  uint32_t v = 0xFFFFFFu - (SYST_CVR & 0xFFFFFFu);
  if (v < last_v) hi += 0x1000000u;
  last_v = v; return hi + v;
}
uint32_t bench_cpu_hz(void) { return 25000000u; }
void bench_print(const char *s) { puts(s); fflush(stdout); }
void bench_marker(int on) { (void)on; }
extern void _exit(int);
int main(void) { initialise_monitor_handles(); SYST_RVR = 0xFFFFFFu; SYST_CVR = 0; SYST_CSR = 5u; int r = bench_run(0); _exit(r); return r; }
