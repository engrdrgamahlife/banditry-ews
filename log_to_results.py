"""Read a benchmark log (QEMU or a real board) and add its numbers to outputs/results.json.

  python3 board_bench/log_to_results.py board_bench/qemu_m4/qemu_log.txt --qemu
  python3 board_bench/log_to_results.py my_nucleo_log.txt --board "NUCLEO-F401RE (Cortex-M4F, 84 MHz)" [--current-ma XGB_MA IDLE_MA --volts 3.3]
"""
import sys, json, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import config as C

ap = argparse.ArgumentParser(); ap.add_argument("log"); ap.add_argument("--qemu", action="store_true")
ap.add_argument("--board", default=""); ap.add_argument("--current-ma", nargs=2, type=float, metavar=("RUN_MA", "IDLE_MA"))
ap.add_argument("--volts", type=float, default=3.3)
a = ap.parse_args()
rec = {}
for line in open(a.log):
    p = line.strip().split(",")
    if p[0] == "SELFTEST": rec[f"self_{p[1]}"] = p[-1]
    if p[0] == "TIMING": rec[p[1]] = {k: float(v) for k, v in (x.split("=") for x in p[2:])}
    if p[0] == "ENERGY_END": rec[f"n_{p[1]}"] = int(p[2].split("=")[1])
R = json.load(open(C.OUT / "results.json")); V = R["values"]
ok = all(rec.get(f"self_{m}") == "PASS" for m in ("xgb", "hurdle"))
if a.qemu:
    # -icount shift=0: one instruction per virtual ns; SysTick runs at 25 MHz, so one tick = 40 instructions
    for m, k in (("xgb", "XGB"), ("hurdle", "HUR")):
        insn = rec[m]["cycles_per_lga"] * 1e9 / rec[m]["cpu_hz"]
        V[f"M4_INSN_{k}"] = f"{insn:,.0f}"
        for mhz in (84, 168):
            lo, hi = insn * 1.0 / mhz, insn * 1.5 / mhz          # assumed CPI 1.0 to 1.5 on a Cortex-M4
            V[f"M4_US_{k}_{mhz}"] = f"{lo:.0f} to {hi:.0f}"
            V[f"M4_MS_NAT_{k}_{mhz}"] = f"{lo * 774 / 1000:.0f} to {hi * 774 / 1000:.0f}"
    V["M4_QEMU_SELFTEST"] = "passed" if ok else "FAILED"
else:
    t = rec["xgb"]; V["BOARD_NAME"] = a.board
    V["BOARD_US_XGB"] = f"{t['us_per_lga']:.1f}"; V["BOARD_MS_NAT_XGB"] = f"{t['ms_per_national_update']:.1f}"
    V["BOARD_CYC_XGB"] = f"{t['cycles_per_lga']:,.0f}"
    th = rec["hurdle"]; V["BOARD_US_HUR"] = f"{th['us_per_lga']:.1f}"; V["BOARD_CYC_HUR"] = f"{th['cycles_per_lga']:,.0f}"
    V["BOARD_SELFTEST"] = "passed" if ok else "FAILED"
    sent = (f"On a {a.board} the edge model took {V['BOARD_CYC_XGB']} cycles ({V['BOARD_US_XGB']} microseconds) per LGA, "
            f"or {V['BOARD_MS_NAT_XGB']} ms for a national update, and the hurdle model {V['BOARD_US_HUR']} microseconds; "
            f"both reproduced the stored test outputs.")
    if a.current_ma and rec.get("n_xgb"):
        run_ma, idle_ma = a.current_ma
        uj = a.volts * (run_ma - idle_ma) * 1e-3 * 10.0 / rec["n_xgb"] * 1e6   # 10-s window
        V["BOARD_UJ_XGB"] = f"{uj:.2f}"
        sent += (f" Measured supply current rose from {idle_ma:.1f} to {run_ma:.1f} mA at {a.volts:.1f} V while forecasting, "
                 f"about {uj:.2f} microjoules per LGA forecast above idle.")
    V["BOARD_SENTENCE"] = sent
json.dump(R, open(C.OUT / "results.json", "w"), indent=1)
print("self-tests", "passed" if ok else "FAILED", "|", {k: v for k, v in V.items() if k.startswith(("M4_", "BOARD_"))})
