// ESP32 (Arduino IDE / arduino-cli, board "ESP32 Dev Module"). Copy bench_core.c, bench_core.h, score_xgb.c,
// score_hurdle.c and test_vectors.h into this sketch folder, open Serial Monitor at 115200 baud.
// Note: the ESP32 has an Xtensa LX6 core, not a Cortex-M4; report it as a second, separate platform.
#include <Arduino.h>
extern "C" {
#include "bench_core.h"
uint32_t bench_cycles(void) { return ESP.getCycleCount(); }
uint32_t bench_cpu_hz(void) { return (uint32_t)getCpuFrequencyMhz() * 1000000u; }
void bench_print(const char *s) { Serial.println(s); }
void bench_marker(int on) { digitalWrite(LED_BUILTIN, on ? HIGH : LOW); }
}
void setup() {
  Serial.begin(115200); delay(1500);
  pinMode(LED_BUILTIN, OUTPUT);
  bench_run(10);
}
void loop() { delay(1000); }
