# On-board benchmark kit (edge XGBoost and hurdle GLM)

This folder runs the two edge models from the paper on a real microcontroller and reports
(1) a self-test against 32 stored LGA-months, (2) cycles and microseconds per LGA forecast and
(3) a 10-second energy window per model. It is generated from the trained models by `make_board_kit.py`
(run it again after `bench.py` whenever the models change).

| File | Purpose |
|---|---|
| `score_xgb.c` | Edge model (depth 3, 200 trees), float32, from m2cgen |
| `score_hurdle.c` | Hurdle GLM (logistic + shifted Poisson), float32 |
| `test_vectors.h` | 32 test inputs and the outputs expected from the float32 C port |
| `bench_core.c/.h` | Portable benchmark (self-test, timing, energy windows) |
| `platform_stm32.c` | Hooks for STM32 Cortex-M4 boards (DWT cycle counter, USART2, LD2) |
| `esp32_bench/esp32_bench.ino` | Hooks for ESP32 (Arduino) |
| `host_test.c` | Quick check on a PC |
| `qemu_m4/` | Emulated Cortex-M4F run (functional check and instruction count) |
| `log_to_results.py` | Adds a board or QEMU log to `outputs/results.json` so the manuscript fills in |

## 1. Check on your PC
```
gcc -O2 -o host_test host_test.c bench_core.c score_xgb.c score_hurdle.c -lm && ./host_test
```
Both lines must say `PASS`.

## 2. STM32 Nucleo (recommended: NUCLEO-F401RE, F411RE or F446RE)
1. In STM32CubeIDE create a project for the board with default peripherals (USART2 and LD2 are set up by default).
2. Copy `bench_core.c`, `bench_core.h`, `score_xgb.c`, `score_hurdle.c`, `test_vectors.h`, `platform_stm32.c` into `Core/Src` (headers into `Core/Inc`).
3. In `main.c`, add `void bench_main(void);` and call `bench_main();` just before the `while (1)` loop.
4. Project properties: optimisation `-O2`, floating point `FPv4-SP-D16`, ABI `hard`.
5. Flash, open a serial terminal at 115200 baud on the ST-LINK COM port and save everything it prints to a text file.

## 3. ESP32 (second platform; Xtensa LX6, not Cortex-M4)
Copy the five C/H files into `esp32_bench/`, open `esp32_bench.ino` in the Arduino IDE (board "ESP32 Dev Module"),
upload, and save the Serial Monitor output (115200 baud).

## 4. Energy (optional but valuable)
Power the board through a USB power meter or an INA219 current sensor at a known voltage.
- Note the current during `IDLE_START`..`IDLE_END` (idle reference) and during `ENERGY_START,xgb`..`ENERGY_END,xgb`
  (LED LD2 is on during each energy window).
- Energy per forecast above idle = V x (I_run - I_idle) x 10 s / inferences (printed on the `ENERGY_END` line).

## 5. Put the numbers into the paper
```
python3 board_bench/log_to_results.py my_log.txt --board "NUCLEO-F401RE (Cortex-M4F, 84 MHz)" --current-ma 24.8 21.3 --volts 3.3
python3 build_manuscript.py && python3 fill_manuscript.py
```
(The `--current-ma` values above are an example of the format only: use your own readings.)

## Emulated Cortex-M4 (already run for the paper)
`sh qemu_m4/run_qemu.sh` builds a bare-metal image for QEMU's `mps2-an386` (Cortex-M4F) and runs the self-test and an
instruction count (`-icount shift=0`, one instruction per virtual nanosecond). QEMU does not model pipeline or flash
wait states, so it gives instructions, not cycles; the paper converts them to a latency range by assuming 1.0 to 1.5
cycles per instruction. Then run `python3 board_bench/log_to_results.py board_bench/qemu_m4/qemu_log.txt --qemu`.
