#!/bin/sh
# Rebuild every result in results/ from the raw data (see data/README.md for how to obtain it).
# Usage: ESTML_END=2026-11-30 sh run_everything.sh
set -e
cd "$(dirname "$0")"
mkdir -p assets
python3 run_all.py            # data, label, panel, monthly models, SHAP, tiers, alerts, calibration
python3 outlook.py            # 12-month model, rolling backtest, outlook for the next calendar year
python3 bench.py              # Python/C latency, compact models, Cortex-M4 footprint, hurdle C, alert encodings
python3 make_board_kit.py     # refresh board_bench/ (models in C + test vectors)
if command -v qemu-system-arm >/dev/null 2>&1; then
  sh board_bench/qemu_m4/run_qemu.sh > /dev/null
  python3 board_bench/log_to_results.py board_bench/qemu_m4/qemu_log.txt --qemu
fi
python3 make_static_figs.py   # Fig. 1 and Fig. 2 from final results
