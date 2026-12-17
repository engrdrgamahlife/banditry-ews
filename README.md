# banditry-ews

Code and results for the paper **"An explainable, IoT-ready edge-AI early-warning design for rural banditry in Nigeria:
architecture, embedded feasibility and LGA-level risk outlook"** (Gbaden, Iliamngee and Joshua; submitted to the
*Journal of Engineering and Applied Science*).

The pipeline builds a monthly panel of fatal banditry incidents for Nigeria's 774 Local Government Areas (LGAs) from
Nigeria Watch records (January 2013 to November 2026), forecasts each LGA one month ahead with Poisson XGBoost,
explains every forecast with TreeSHAP, issues calibrated surge alerts, produces a 12-month outlook for 2027, and
measures what the forecasting core would cost on an ARM Cortex-M4 edge gateway.

**This is research code. No part of the early-warning system has been deployed or field-tested. Forecasts must not be
used on their own to justify force, arrests or restrictions on any community; see the paper, Section 5.4.**

## Repository layout

| Path | Contents |
|---|---|
| `config.py` | Paths, study period (`ESTML_END`), random seed, tier cut-offs |
| `ngw.py` | Nigeria Watch loader, banditry label rules, LGA name matching |
| `estml.py` | Panel and features, models (baselines, Poisson/NB/hurdle regressions, random forest, XGBoost), evaluation |
| `run_all.py` | Monthly forecasting experiment, SHAP, risk tiers, surge alerts, calibration, label check |
| `outlook.py` | 12-month model, 2019-2025 rolling backtest, 2027 outlook |
| `bench.py` | Python and C latency, compact models, Cortex-M4 flash/stack, hurdle model in C, SMS/LoRa alert sizes |
| `figures.py`, `make_static_figs.py` | All figures |
| `board_bench/` | Kit to run both edge models on an STM32 Nucleo or ESP32 board, and on an emulated Cortex-M4 (QEMU) |
| `results/` | The exact results reported in the paper: `results.json`, tables, figures, trained models |
| `additional_files/` | Additional file 1 (2027 outlook, all LGAs) and Additional file 2 (label check: IDs and labels only) |
| `data/` | How to obtain the raw data, export IDs, and the IDs of the 2,916 incidents analysed |

## Reproduce the results

```
pip install -r requirements.txt
# put the Nigeria Watch exports and the OCHA boundary file in data/ (see data/README.md)
ESTML_END=2026-11-30 sh run_everything.sh
```
Results are written to `outputs/`; they should match `results/` (timings depend on the computer).
The full run takes about 6 minutes on a two-core machine. The embedded steps need `gcc` and `arm-none-eabi-gcc`;
the emulated Cortex-M4 run also needs `qemu-system-arm` and is skipped if it is not installed.

To time the models on real hardware, follow `board_bench/README.md`.

## Data and licences
Raw Nigeria Watch and OCHA data are not redistributed; please obtain them from the sources in `data/README.md` and
follow their terms of use. The code is released under the MIT licence (`LICENSE`). If you use it, please cite the
paper and the archived version of this repository (`CITATION.cff`).

## Contact
Amah Gideon Gbaden, Federal University of Applied Sciences Kachia, Kaduna State, Nigeria. gideon.amah@fuask.edu.ng
