#!/bin/sh
# Functional check and instruction count of both edge models on an emulated Cortex-M4F (QEMU mps2-an386).
# Needs: arm-none-eabi-gcc (with newlib rdimon) and qemu-system-arm >= 7.
set -e
cd "$(dirname "$0")"
arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 -O2 --specs=rdimon.specs -nostartfiles \
  -T mps2.ld -o bench_m4.elf startup.c ../bench_core.c ../score_xgb.c ../score_hurdle.c -lm
qemu-system-arm -machine mps2-an386 -cpu cortex-m4 -icount shift=0 -nographic \
  -semihosting-config enable=on,target=native -kernel bench_m4.elf | tee qemu_log.txt
