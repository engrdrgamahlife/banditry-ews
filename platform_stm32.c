/* STM32 (Cortex-M4, e.g. NUCLEO-F401RE / F411RE / F446RE) hooks.
 * In STM32CubeIDE: create a project for your board, enable USART2 (ST-LINK virtual COM port, 115200 8N1),
 * add bench_core.c, score_xgb.c, score_hurdle.c, test_vectors.h and this file, then call bench_main() from main()
 * after HAL_Init(), SystemClock_Config() and MX_USART2_UART_Init(). Build with -O2 (or -Os) and FPU hard ABI. */
#include <string.h>
#include "main.h"              /* CubeMX-generated: HAL, huart2, LD2_GPIO_Port/LD2_Pin */
#include "bench_core.h"
extern UART_HandleTypeDef huart2;

uint32_t bench_cycles(void) { return DWT->CYCCNT; }
uint32_t bench_cpu_hz(void) { return HAL_RCC_GetHCLKFreq(); }
void bench_print(const char *s) {
  HAL_UART_Transmit(&huart2, (uint8_t *)s, (uint16_t)strlen(s), 1000);
  HAL_UART_Transmit(&huart2, (uint8_t *)"\r\n", 2, 100);
}
void bench_marker(int on) { HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, on ? GPIO_PIN_SET : GPIO_PIN_RESET); }

void bench_main(void) {
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;   /* enable the DWT cycle counter */
  DWT->CYCCNT = 0; DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  bench_run(10);                                    /* 10-second energy windows */
  while (1) { }
}
