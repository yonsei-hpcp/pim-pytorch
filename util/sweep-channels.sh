#!/bin/bash
#
# Sweep the number of PIM channels used by GEMV and report the latency (in DRAM
# cycles) of each phase. Run it inside the image (on the host, torch fails to
# import against the host libstdc++), e.g.
#   ./util/run-docker.sh ./util/sweep-channels.sh
#
# result: PASSED/FAILED is gemv.py's accuracy check (MAE < 2%), which the fp16
# PIM output misses for large N (e.g. ~2.9% at 4096x4096) while the cycle counts
# are still valid. ERROR means the run did not finish.
#
# SWEEP_CHANNELS: channel counts to run (powers of 2, <= 64). Default: 1 2 4 ... 64
# SWEEP_SIZES:    GEMV sizes (MxN) to run. Default: 1024x1024 4096x4096
# SWEEP_CSV:      CSV file to write. Default: sweep-channels.csv in the repo root
# GEMV_DRAM_BUF, ADDRESS_MAPPING_SCHEME (a single scheme): passed to run-pytorch.sh

REPO_DIR="$(realpath "$(dirname "$0")/..")"

CHANNELS="${SWEEP_CHANNELS:-1 2 4 8 16 32 64}"
SIZES="${SWEEP_SIZES:-1024x1024 4096x4096}"
CSV="${SWEEP_CSV:-$REPO_DIR/sweep-channels.csv}"

PHASES="load_weight copy_weight run_PIM copy_result store_result total"

echo "size,channels,$(echo $PHASES | tr ' ' ','),result" > "$CSV"

status=0
for size in $SIZES; do
  for ch in $CHANNELS; do
    out="$(GEMV_SIZE="$size" GEMV_NUM_CHANNELS="$ch" "$REPO_DIR/util/run-pytorch.sh" 2>&1)"
    # PASSED/FAILED is gemv.py's accuracy check; ERROR means the run itself died
    # (e.g. torch fails to import outside the image), so show why
    if grep -q "PASSED" <<< "$out"; then
      result=PASSED
    elif grep -q "^total: " <<< "$out"; then
      result=FAILED
      status=1
    else
      result=ERROR
      status=1
      echo "[$size, $ch channels] run failed:" >&2
      tail -5 <<< "$out" >&2
    fi

    row="$size,$ch"
    for phase in $PHASES; do
      row="$row,$(sed -n "s/^$phase: \([0-9]*\)$/\1/p" <<< "$out" | tail -1)"
    done
    echo "$row,$result" >> "$CSV"
    echo "$row,$result" >&2
  done
done

echo
# the image has no column(1)
awk -F, '{ for (i = 1; i <= NF; i++) printf "%-13s", $i; print "" }' "$CSV"
exit $status
