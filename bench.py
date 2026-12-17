"""Edge / IoT engineering benchmarks for the early-warning model.

    python bench.py          (after run_all.py; adds values, tables and a figure to outputs/results.json)

Measures, on the machine it runs on:
1. Python inference latency (single thread) for one national monthly update (774 LGAs) and per LGA.
2. TreeSHAP explanation time for one monthly update.
3. Peak resident memory of a stand-alone inference process.
4. Model size (UBJ, JSON, gzip).
5. Compact variants (fewer / shallower trees): test deviance vs size, exported to C with m2cgen,
   compiled for ARM Cortex-M4 (flash/RAM from arm-none-eabi-size) and for x86-64 (native latency).
6. Alert encodings: a GSM-7 SMS text with the top SHAP reasons, and a 6-byte binary LoRa payload.
"""
import gzip
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd

import config as C
import estml as E
import ngw
import figures as FG

OUT = C.OUT
BD = OUT / "bench"; BD.mkdir(exist_ok=True)
R = json.load(open(OUT / "results.json", encoding="utf-8")); V, TABLES = R["values"], R["tables"]
meta = json.load(open(OUT / "models" / "meta.json"))
feats, params, n_trees = meta["feats"], meta["params"], meta["n_trees"]


def f(x, d=2):
    return f"{x:,.{d}f}"


def table(name, df, title):
    df.to_csv(OUT / "tables" / f"{name}.csv", index=False)
    TABLES[name] = {"title": title, "header": list(map(str, df.columns)),
                    "rows": [[str(v) for v in r] for r in df.astype(object).values.tolist()]}


import xgboost as xgb
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
V["BENCH_CPU"] = cpu; V["BENCH_PY"] = platform.python_version(); V["BENCH_XGB"] = xgb.__version__

# ------------------------------------------------------------------ data (same panel as run_all)
lga = E.load_boundaries()
raw, *_ = ngw.load(C.NGW_DIR); raw, *_ = ngw.match_lgas(raw, lga); ev, *_ = ngw.label(raw)
ev = ev[ev[C.LGA_ID].notna()]
W, _ = E.queen_weights(lga)
panel, groups, Y, months = E.build_panel(ev, lga, W)
yrs = panel.period.dt.year
full = panel[yrs < C.TEST_YEARS[0]]; test = panel[yrs.isin(C.TEST_YEARS)]
train_v, valid_v = panel[yrs < C.VALID_YEAR], panel[yrs == C.VALID_YEAR]   # selection uses the validation year only
one_month = test[test.period == test.period.max()][feats]          # one national update = 774 LGAs

# ------------------------------------------------------------------ 1-4: deployed model
model_path = OUT / "models" / "xgb_monthly.ubj"
bst = xgb.Booster(); bst.load_model(str(model_path)); bst.set_param({"nthread": 1})
X1 = one_month.values.astype(np.float32)
for _ in range(20): bst.inplace_predict(X1)
t = []
for _ in range(300):
    t0 = time.perf_counter(); bst.inplace_predict(X1); t.append(time.perf_counter() - t0)
lat_batch = np.median(t) * 1e3
row = X1[:1]; t = []
for _ in range(2000):
    t0 = time.perf_counter(); bst.inplace_predict(row); t.append(time.perf_counter() - t0)
lat_row = np.median(t) * 1e6
import shap
ex = shap.TreeExplainer(bst)
ts = []
for _ in range(5):
    t0 = time.perf_counter(); sv = ex.shap_values(one_month); ts.append(time.perf_counter() - t0)
shap_ms = np.median(ts) * 1e3
V["LAT_BATCH_MS"] = f(lat_batch, 2); V["LAT_ROW_US"] = f(lat_row, 0); V["SHAP_BATCH_MS"] = f(shap_ms, 0)
V["SHAP_PER_LGA_MS"] = f(shap_ms / len(one_month), 2)

json_path = BD / "xgb_monthly.json"; bst.save_model(str(json_path))
size_ubj = os.path.getsize(model_path); size_json = os.path.getsize(json_path)
size_gz = len(gzip.compress(open(model_path, "rb").read(), 9))
V["SIZE_UBJ_KB"] = f(size_ubj / 1024, 0); V["SIZE_JSON_KB"] = f(size_json / 1024, 0); V["SIZE_GZ_KB"] = f(size_gz / 1024, 0)

np.save(BD / "one_month.npy", X1)
probe = f'''
import resource, numpy as np, xgboost as xgb, shap, sys
b = xgb.Booster(); b.load_model("{model_path}"); b.set_param({{"nthread": 1}})
X = np.load("{BD / 'one_month.npy'}"); b.inplace_predict(X)
r1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
shap.TreeExplainer(b).shap_values(X)
r2 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(r1, r2)'''
base = subprocess.run([sys.executable, "-c", "import resource, numpy, xgboost, shap; print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)"],
                      capture_output=True, text=True).stdout.split()
r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True).stdout.split()
V["RSS_INFER_MB"] = f(int(r[0]) / 1024, 0); V["RSS_SHAP_MB"] = f(int(r[1]) / 1024, 0); V["RSS_IMPORTS_MB"] = f(int(base[0]) / 1024, 0)

# ------------------------------------------------------------------ 5: compact variants -> C -> Cortex-M4
import m2cgen as m2c
gcc, arm, size_tool = shutil.which("gcc"), shutil.which("arm-none-eabi-gcc"), shutil.which("arm-none-eabi-size") or shutil.which("size")
Xte = test[feats].values.astype(np.float64); yte = test.y.values
variants = [(2, 50), (3, 25), (3, 50), (3, 100), (3, 200), (params.get("max_depth", 3), n_trees)]
seen, rows = set(), []
harness = r'''
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
double score(double * input);
int main(int argc, char **argv) {
  int n, d; FILE *fp = fopen(argv[1], "rb"); fread(&n, 4, 1, fp); fread(&d, 4, 1, fp);
  double *X = malloc(sizeof(double) * n * d); fread(X, 8, (size_t)n * d, fp); fclose(fp);
  FILE *fo = fopen(argv[2], "wb");
  for (int i = 0; i < n; i++) { double s = score(X + (size_t)i * d); fwrite(&s, 8, 1, fo); }
  fclose(fo);
  int reps = atoi(argv[3]); struct timespec a, b; volatile double acc = 0;
  clock_gettime(CLOCK_MONOTONIC, &a);
  for (int r = 0; r < reps; r++) for (int i = 0; i < 774 && i < n; i++) acc += score(X + (size_t)i * d);
  clock_gettime(CLOCK_MONOTONIC, &b);
  printf("%.6f\n", ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / (double)reps / (n < 774 ? n : 774));
  return 0;
}
'''
open(BD / "harness.c", "w").write(harness)
harness32 = r'''
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
float score(float * input);
int main(int argc, char **argv) {
  int n, d; FILE *fp = fopen(argv[1], "rb"); if (fread(&n, 4, 1, fp) != 1 || fread(&d, 4, 1, fp) != 1) return 1;
  double *X = malloc(sizeof(double) * (size_t)n * d); if (fread(X, 8, (size_t)n * d, fp) != (size_t)n * d) return 1; fclose(fp);
  float *Xf = malloc(sizeof(float) * (size_t)n * d); for (size_t k = 0; k < (size_t)n * d; k++) Xf[k] = (float)X[k];
  FILE *fo = fopen(argv[2], "wb");
  for (int i = 0; i < n; i++) { double s = score(Xf + (size_t)i * d); fwrite(&s, 8, 1, fo); }
  fclose(fo);
  int reps = atoi(argv[3]); int m = n < 774 ? n : 774; struct timespec a, b; volatile float acc = 0;
  clock_gettime(CLOCK_MONOTONIC, &a);
  for (int r = 0; r < reps; r++) for (int i = 0; i < m; i++) acc += score(Xf + (size_t)i * d);
  clock_gettime(CLOCK_MONOTONIC, &b);
  printf("%.6f\\n", ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / (double)reps / m);
  return 0;
}
'''
open(BD / "harness32.c", "w").write(harness32)
with open(BD / "xte.bin", "wb") as fh:
    np.array([len(Xte), Xte.shape[1]], dtype=np.int32).tofile(fh); np.nan_to_num(Xte).astype(np.float64).tofile(fh)
for depth, trees in variants:
    if (depth, trees) in seen: continue
    seen.add((depth, trees))
    p = dict(params); p["max_depth"] = depth
    mv = E.fit_xgb(train_v[feats], train_v.y, params=p, n_estimators=trees)[0]
    vdev = E.poisson_deviance(valid_v.y.values, np.clip(mv.predict(valid_v[feats]), 1e-9, None))
    m = E.fit_xgb(full[feats], full.y, params=p, n_estimators=trees)[0]
    mu = np.clip(m.predict(test[feats]), 1e-9, None)
    dev = E.poisson_deviance(yte, mu)
    raw_ubj = m.get_booster().save_raw("ubj")
    code = m2c.export_to_c(m)
    cfg = json.loads(m.get_booster().save_config())
    bs = float(str(cfg["learner"]["learner_model_param"]["base_score"]).strip("[]"))
    base_margin = np.log(bs)  # count:poisson keeps base_score on the response scale; the margin starts at log(base_score)
    code = re.sub(r"return nan \+", f"return {base_margin:.17g} +", code)
    tag = f"d{depth}_t{trees}"
    cfile = BD / f"model_{tag}.c"; open(cfile, "w").write(code)
    rec = {"Depth": depth, "Trees": trees, "Validation deviance": vdev, "Test deviance": dev, "UBJ size (KB)": len(raw_ubj) / 1024,
           "C source (KB)": len(code.encode()) / 1024}
    # float32 build: XGBoost itself evaluates splits in single precision, so this is the faithful port
    fcode = re.sub(r"\bdouble\b", "float", code)
    fcode = re.sub(r"(\d+\.\d+(?:[eE][-+]?\d+)?)(?![\w.])", r"\1f", fcode)
    ffile = BD / f"model_{tag}_f32.c"; open(ffile, "w").write(fcode)
    exe32 = BD / f"run_{tag}_f32"
    subprocess.run([gcc, "-O2", "-o", str(exe32), str(BD / "harness32.c"), str(ffile), "-lm"], check=True, capture_output=True)
    o = subprocess.run([str(exe32), str(BD / "xte.bin"), str(BD / f"out32_{tag}.bin"), "300"], capture_output=True, text=True, check=True)
    rec["C latency per LGA (us)"] = float(o.stdout.replace("\\n", "").strip()) / 1000
    c32 = np.exp(np.fromfile(BD / f"out32_{tag}.bin", dtype=np.float64))
    rec["Max |float32 C - Python|"] = float(np.max(np.abs(c32 - mu)))
    if arm:
        obj = BD / f"model_{tag}_m4.o"
        subprocess.run([arm, "-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv4-sp-d16", "-Os",
                        "-fstack-usage", "-c", "-o", str(obj), str(ffile)], check=True, cwd=str(BD))
        so = subprocess.run([size_tool, str(obj)], capture_output=True, text=True, check=True).stdout.splitlines()[1].split()
        rec["Cortex-M4 flash (KB)"] = (int(so[0]) + int(so[1])) / 1024
        su = open(BD / f"model_{tag}_m4.su").read().split()
        rec["Cortex-M4 stack (B)"] = int(next(x for x in su if x.isdigit()))
    rows.append(rec)

# hurdle GLM (logistic + shifted Poisson) as plain C: the statistical model closest to XGBoost in Table 5
hpv = E.HurdlePoisson().fit(train_v[feats], train_v.y)
hur_vdev = E.poisson_deviance(valid_v.y.values, np.clip(hpv.predict(valid_v[feats]), 1e-9, None))
hp = E.HurdlePoisson().fit(full[feats], full.y)
mu_h = np.clip(hp.predict(test[feats]), 1e-9, None)
def _arr(v): return "{" + ", ".join(f"{x:.9e}f" for x in np.asarray(v).ravel()) + "}"
sz, lz = hp.zero_.named_steps["standardscaler"], hp.zero_.named_steps["logisticregression"]
ss, pz = hp.size_.named_steps["standardscaler"], hp.size_.named_steps["poissonregressor"]
D = len(feats)
hcode = f"""#include <math.h>
#define D {D}
static const float MZ[D] = {_arr(sz.mean_)}; static const float SZ[D] = {_arr(sz.scale_)};
static const float WZ[D] = {_arr(lz.coef_)}; static const float BZ = {float(lz.intercept_[0]):.9e}f;
static const float MS[D] = {_arr(ss.mean_)}; static const float SS[D] = {_arr(ss.scale_)};
static const float WS[D] = {_arr(pz.coef_)}; static const float BS = {float(pz.intercept_):.9e}f;
float score(float *x) {{
  float a = BZ, b = BS;
  for (int j = 0; j < D; j++) {{
    float t = x[j] != x[j] ? 0.0f : x[j];
    float z = (t < 0 ? -1.0f : 1.0f) * log1pf(fabsf(t));
    a += WZ[j] * (z - MZ[j]) / SZ[j]; b += WS[j] * (z - MS[j]) / SS[j];
  }}
  float p = 1.0f / (1.0f + expf(-a));
  return logf(p * (1.0f + expf(b)));   /* log of expected count, as for the tree models */
}}
"""
hfile = BD / "model_hurdle_f32.c"; open(hfile, "w").write(hcode)
exeh = BD / "run_hurdle_f32"
subprocess.run([gcc, "-O2", "-o", str(exeh), str(BD / "harness32.c"), str(hfile), "-lm"], check=True, capture_output=True)
o = subprocess.run([str(exeh), str(BD / "xte.bin"), str(BD / "out32_hurdle.bin"), "300"], capture_output=True, text=True, check=True)
hrec = {"Model": "Hurdle GLM", "Depth": np.nan, "Trees": np.nan, "Validation deviance": hur_vdev, "Test deviance": E.poisson_deviance(yte, mu_h),
        "UBJ size (KB)": np.nan, "C source (KB)": len(hcode.encode()) / 1024,
        "C latency per LGA (us)": float(o.stdout.replace("\\n", "").strip()) / 1000,
        "Max |float32 C - Python|": float(np.max(np.abs(np.exp(np.fromfile(BD / "out32_hurdle.bin", dtype=np.float64)) - mu_h)))}
if arm:
    obj = BD / "model_hurdle_m4.o"
    subprocess.run([arm, "-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv4-sp-d16", "-Os",
                    "-fstack-usage", "-c", "-o", str(obj), str(hfile)], check=True, cwd=str(BD))
    so = subprocess.run([size_tool, str(obj)], capture_output=True, text=True, check=True).stdout.splitlines()[1].split()
    hrec["Cortex-M4 flash (KB)"] = (int(so[0]) + int(so[1])) / 1024
    su = open(BD / "model_hurdle_m4.su").read().split()
    hrec["Cortex-M4 stack (B)"] = int(next(x for x in su if x.isdigit()))
for r_ in rows: r_["Model"] = "XGBoost"
cm = pd.DataFrame(rows).sort_values(["Depth", "Trees"])
# Selection uses the validation year only; the test years are reported but play no part in choosing a model.
best_vdev = cm["Validation deviance"].min()
cm["Validation vs best (%)"] = 100 * (cm["Validation deviance"] - best_vdev) / best_vdev
best_dev = cm["Test deviance"].min()
cm["Deviance vs best (%)"] = 100 * (cm["Test deviance"] - best_dev) / best_dev
_sk = "Cortex-M4 flash (KB)" if arm else "C source (KB)"
edge = cm[cm["Validation vs best (%)"] <= 2.0].sort_values(_sk).iloc[0]
lean = cm[cm["Validation vs best (%)"] <= 5.0].sort_values(_sk).iloc[0]
dep = cm[(cm.Depth == params.get("max_depth", 3)) & (cm.Trees == n_trees)].iloc[0]
V["EDGE_DEPTH"] = str(int(edge.Depth)); V["EDGE_TREES"] = str(int(edge.Trees))
V["EDGE_DEV_PCT"] = f(edge["Deviance vs best (%)"], 1); V["EDGE_VDEV_PCT"] = f(edge["Validation vs best (%)"], 1); V["EDGE_FLASH_KB"] = f(edge.get("Cortex-M4 flash (KB)", np.nan), 1)
V["EDGE_STACK_B"] = str(int(edge.get("Cortex-M4 stack (B)", 0))); V["EDGE_C_US"] = f(edge["C latency per LGA (us)"], 2)
V["EDGE_F32_ERR"] = f"{edge['Max |float32 C - Python|']:.1e}"
V["LEAN_TREES"] = str(int(lean.Trees)); V["LEAN_DEPTH"] = str(int(lean.Depth)); V["LEAN_DEV_PCT"] = f(lean["Deviance vs best (%)"], 1); V["LEAN_VDEV_PCT"] = f(lean["Validation vs best (%)"], 1)
V["LEAN_FLASH_KB"] = f(lean.get("Cortex-M4 flash (KB)", np.nan), 1); V["LEAN_STACK_B"] = str(int(lean.get("Cortex-M4 stack (B)", 0)))
_smaller = cm[cm[_sk] < edge[_sk]].sort_values(_sk, ascending=False)
if int(lean.Trees) == int(edge.Trees) and int(lean.Depth) == int(edge.Depth):
    if len(_smaller):
        nx = _smaller.iloc[0]
        V["LEAN_SENTENCE"] = (f"No smaller variant came within 5% of the best validation deviance: the next smaller one, depth {int(nx.Depth)} "
                              f"with {int(nx.Trees)} trees, needs {nx[_sk]:.1f} KB of flash but was {nx['Validation vs best (%)']:.1f}% worse on "
                              f"the validation year and {nx['Deviance vs best (%)']:.1f}% worse on the test years.")
    else:
        V["LEAN_SENTENCE"] = "No smaller variant was trained."
else:
    V["LEAN_SENTENCE"] = (f"A lean option, depth {int(lean.Depth)} with {int(lean.Trees)} trees, was {lean['Validation vs best (%)']:.1f}% worse on "
                          f"validation and {lean['Deviance vs best (%)']:.1f}% worse on test, but needs only {lean[_sk]:.1f} KB of flash and "
                          f"{int(lean.get('Cortex-M4 stack (B)', 0))} bytes of stack.")
V["DEP_FLASH_KB"] = f(dep.get("Cortex-M4 flash (KB)", np.nan), 1); V["DEP_TREES"] = str(int(dep.Trees))
V["DEP_C_US"] = f(dep["C latency per LGA (us)"], 2)
V["N_VARIANTS"] = str(len(cm))
V["VAR_DEPTHS"] = " and ".join(str(int(x)) for x in sorted(cm.Depth.unique())) if cm.Depth.nunique() < 3 else f"{int(cm.Depth.min())} to {int(cm.Depth.max())}"
V["VAR_TREES_MIN"], V["VAR_TREES_MAX"] = str(int(cm.Trees.min())), str(int(cm.Trees.max()))
V["HUR_VDEV_PCT"] = f(100 * (hur_vdev - best_vdev) / best_vdev, 1)
V["BOARD_SENTENCE"] = ("We have not yet timed the models on a physical board or measured their energy use; the benchmark kit released "
                       "with the code (board_bench) runs the same self-test, timing and energy protocol on an STM32 Nucleo or ESP32 board.")
FG.tradeoff(cm, OUT / "figures" / "fig8_edge_tradeoff.png")
cmx = cm.copy()
hd = pd.DataFrame([hrec]); hd["Deviance vs best (%)"] = 100 * (hd["Test deviance"] - best_dev) / best_dev
hd["Validation vs best (%)"] = 100 * (hd["Validation deviance"] - best_vdev) / best_vdev
V["HUR_DEV"] = f(hrec["Test deviance"], 3); V["HUR_DEV_PCT"] = f(hd["Deviance vs best (%)"].iloc[0], 1)
V["HUR_FLASH_B"] = str(int(round(hrec.get("Cortex-M4 flash (KB)", 0) * 1024))); V["HUR_STACK_B"] = str(int(hrec.get("Cortex-M4 stack (B)", 0)))
V["HUR_C_US"] = f(hrec["C latency per LGA (us)"], 2); V["HUR_ERR"] = f"{hrec['Max |float32 C - Python|']:.1e}"
show = pd.concat([cmx, hd], ignore_index=True)
for c, d in [("Validation deviance", 3), ("Validation vs best (%)", 1), ("Test deviance", 3), ("UBJ size (KB)", 1), ("C source (KB)", 1), ("C latency per LGA (us)", 2),
             ("Cortex-M4 flash (KB)", 1), ("Deviance vs best (%)", 1)]:
    if c in show: show[c] = show[c].map(lambda v: f(v, d))
show["Max |float32 C - Python|"] = show["Max |float32 C - Python|"].map(lambda v: f"{v:.1e}")
for c in ["Depth", "Trees"]:
    show[c] = show[c].map(lambda v: "n/a" if pd.isna(v) else str(int(v)))
show["UBJ size (KB)"] = show["UBJ size (KB)"].map(lambda v: "n/a" if str(v) == "nan" else v)
show = show[["Model", "Depth", "Trees", "Validation deviance", "Validation vs best (%)", "Test deviance", "Deviance vs best (%)", "Cortex-M4 flash (KB)",
             "Cortex-M4 stack (B)", "C latency per LGA (us)", "Max |float32 C - Python|"]]
table("compact_models", show, "Compact model variants: accuracy, size and embedded footprint (test years)")

# ------------------------------------------------------------------ 6: alert encodings
inv = {n: i for i, n in enumerate(feats)}
short = {"hist_mean": "LONGRUN", "state_roll3_excl": "STATE", "nb_roll3": "NBR3", "nb_lag1": "NBR1", "lag1": "LAST1",
         "lag2": "LAST2", "lag3": "LAST3", "lag12": "LASTYR", "roll3": "AVG3", "roll6": "AVG6", "roll12": "AVG12",
         "fatal_roll3": "DEATHS3", "months_since_event": "QUIET", "dry_season": "DRY", "month_sin": "MONTH",
         "month_cos": "MONTH", "log_area": "AREA", "lat": "LOC", "lon": "LOC", "dist_border_km": "BORDER"}
thr = E.surge_thresholds(full)
mu_m = bst.inplace_predict(one_month.values.astype(np.float32))
te_last = test[test.period == test.period.max()]
pr = E.surge_prob(mu_m, te_last[C.LGA_ID].map(thr).fillna(1).values)
names = lga.set_index(C.LGA_ID)[C.LGA_NAME]; stn = lga.set_index(C.LGA_ID)[C.STATE_NAME]
GSM7 = set("@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞ ÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà")
lens, ok7, examples = [], 0, []
mon = te_last.period.iloc[0]
order = np.argsort(-pr)
for j in order[:200]:
    code = te_last[C.LGA_ID].iloc[j]
    s = sv[j]; top = np.argsort(-np.abs(s))[:3]
    reasons = ",".join(f"{short[feats[k]]}{'+' if s[k] > 0 else '-'}" for k in top)
    msg = (f"EWS {mon.strftime('%b%y').upper()} {names[code][:16]} ({stn[code][:10]}) "
           f"P={100 * pr[j]:.0f}% surge. Why: {reasons}. Verify locally before action.")
    lens.append(len(msg)); ok7 += all(ch in GSM7 for ch in msg)
    if len(examples) < 2: examples.append(msg)
V["SMS_MAXLEN"] = str(max(lens)); V["SMS_MEDLEN"] = str(int(np.median(lens)))
V["SMS_FIT_PCT"] = f(100 * np.mean(np.array(lens) <= 160), 0); V["SMS_GSM7_PCT"] = f(100 * ok7 / len(lens), 0)
V["SMS_EXAMPLE"] = examples[0]
# 6-byte LoRa payload: LGA index (10 bits) | months since Jan 2013 (8) | P*100 (7) | tier (2) | 3 reasons x (5-bit id + sign) (18) = 45 bits
nbits = 10 + 8 + 7 + 2 + 3 * 6
V["LORA_BITS"] = str(nbits); V["LORA_BYTES"] = str(int(np.ceil(nbits / 8)))
n_alert = int((pr >= meta["ew_cut"]).sum())
V["ALERTS_LAST_MONTH"] = str(n_alert); V["ALERT_MONTH"] = mon.strftime("%B %Y")
V["NATIONAL_SMS_BYTES"] = f(n_alert * 140 / 1024, 1)
json.dump({"values": V, "tables": TABLES}, open(OUT / "results.json", "w"), indent=1, ensure_ascii=False)
print(cm.round(3).to_string()); print({k: V[k] for k in V if k.startswith(("LAT", "SHAP_B", "SHAP_P", "SIZE", "RSS", "EDGE", "DEP", "SMS", "LORA", "ALERT", "NATIONAL"))})
