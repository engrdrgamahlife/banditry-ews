#include <stdio.h>
#include <math.h>
#include "bench_core.h"
#include "test_vectors.h"

float score_xgb(float *x);      /* log expected count, edge XGBoost model (score_xgb.c) */
float score_hurdle(float *x);   /* log expected count, hurdle GLM (score_hurdle.c) */

#define N_LGA 774
#define REPS 20
static volatile float sink;
static char line[160];

static int self_test(const char *name, float (*fn)(float *), const float *expect) {
  float worst = 0.0f;
  for (int i = 0; i < N_VEC; i++) {
    float d = fabsf(fn((float *)VEC_X[i]) - expect[i]);
    if (d > worst) worst = d;
  }
  snprintf(line, sizeof line, "SELFTEST,%s,max_abs_err_log=%.3g,%s", name, (double)worst, worst < 1e-4f ? "PASS" : "FAIL");
  bench_print(line);
  return worst < 1e-4f ? 0 : 1;
}

/* One "national update" = 774 forecasts, cycling through the stored vectors. */
static void time_model(const char *name, float (*fn)(float *)) {
  uint32_t hz = bench_cpu_hz(), best = 0xFFFFFFFFu; uint64_t total = 0;
  for (int r = 0; r < REPS; r++) {
    uint32_t t0 = bench_cycles();
    for (int i = 0; i < N_LGA; i++) sink += fn((float *)VEC_X[i % N_VEC]);
    uint32_t dt = bench_cycles() - t0;          /* unsigned wrap-safe for runs < 2^32 cycles */
    total += dt; if (dt < best) best = dt;
  }
  double cyc = (double)best / N_LGA;
  snprintf(line, sizeof line, "TIMING,%s,cpu_hz=%lu,cycles_per_lga=%.1f,us_per_lga=%.3f,ms_per_national_update=%.3f,mean_ms=%.3f",
           name, (unsigned long)hz, cyc, 1e6 * cyc / hz, 1e3 * (double)best / hz, 1e3 * (double)total / REPS / hz);
  bench_print(line);
}

/* Energy window: run the model back to back for `seconds`, marker high; measure current with a meter or INA219. */
static void energy_window(const char *name, float (*fn)(float *), int seconds) {
  uint32_t hz = bench_cpu_hz(), elapsed = 0, last = bench_cycles(); unsigned long n = 0;
  snprintf(line, sizeof line, "ENERGY_START,%s,seconds=%d", name, seconds); bench_print(line);
  bench_marker(1);
  while (elapsed < (uint32_t)seconds) {
    for (int i = 0; i < N_LGA; i++) sink += fn((float *)VEC_X[i % N_VEC]);
    n += N_LGA;
    uint32_t now = bench_cycles();
    if (now - last >= hz) { elapsed++; last += hz; }
  }
  bench_marker(0);
  snprintf(line, sizeof line, "ENERGY_END,%s,inferences=%lu", name, n); bench_print(line);
}

int bench_run(int energy_seconds) {
  int fail = 0;
  bench_print("BANDITRY-EWS BOARD BENCHMARK v1");
  fail |= self_test("xgb", score_xgb, VEC_XGB);
  fail |= self_test("hurdle", score_hurdle, VEC_HURDLE);
  if (energy_seconds < 0) { bench_print(fail ? "RESULT,FAIL" : "RESULT,PASS"); return fail; }   /* self-test only */
  time_model("xgb", score_xgb);
  time_model("hurdle", score_hurdle);
  if (energy_seconds > 0) {
    { uint32_t hz = bench_cpu_hz(), t0 = bench_cycles(), e = 0;   /* idle reference: busy-wait, marker low */
      bench_print("IDLE_START,seconds=5"); while (e < 5) { if (bench_cycles() - t0 >= hz) { e++; t0 += hz; } } bench_print("IDLE_END"); }
    energy_window("xgb", score_xgb, energy_seconds);
    energy_window("hurdle", score_hurdle, energy_seconds);
  }
  bench_print(fail ? "RESULT,FAIL" : "RESULT,PASS");
  return fail;
}
