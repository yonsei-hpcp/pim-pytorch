#!/bin/bash
#
# Sweep the address mapping scheme and report the GEMV latency (in DRAM cycles) of
# each phase. Run it inside the image (on the host, torch fails to import against
# the host libstdc++), e.g.
#   ./util/run-docker.sh ./util/sweep-schemes.sh
#
# The PIM layout is built with the inverse of the active scheme (Kernel::genAddr),
# so copy_weight/run_PIM/copy_result should not depend on it; the scheme matters
# for the plain DRAM buffers of GEMV_DRAM_BUF=1 (load_weight/store_result), whose
# spread over channels and banks is recorded in the w_*/o_* columns.
#
# result: PASSED/FAILED is gemv.py's accuracy check (MAE < 2%), which the fp16
# PIM output misses for large N while the cycle counts are still valid. ERROR
# means the run did not finish (e.g. a DRAM buffer falls outside its rows under
# that scheme); the reason is printed to stderr.
#
# SWEEP_SCHEMES:   schemes to run (1-8). Default: 1 2 3 4 5 6 7 8
# SWEEP_SIZES:     GEMV sizes (MxN). Default: 1024x1024 4096x4096
# SWEEP_CHANNELS:  PIM channel counts (powers of 2, <= 64). Default: 64
# SWEEP_DRAM_BUF:  GEMV_DRAM_BUF values. Default: 0 1
# SWEEP_CSV:       CSV file to write. Default: sweep-schemes.csv in the repo root

REPO_DIR="$(realpath "$(dirname "$0")/..")"

SCHEMES="${SWEEP_SCHEMES:-1 2 3 4 5 6 7 8}"
SIZES="${SWEEP_SIZES:-1024x1024 4096x4096}"
CHANNELS="${SWEEP_CHANNELS:-64}"
DRAM_BUFS="${SWEEP_DRAM_BUF:-0 1}"
CSV="${SWEEP_CSV:-$REPO_DIR/sweep-schemes.csv}"

PHASES="load_weight copy_weight run_PIM copy_result store_result total"

echo "scheme,size,channels,dram_buf,$(echo $PHASES | tr ' ' ','),w_chans,w_banks,o_chans,o_banks,result" > "$CSV"

# "<name>: N B over C channels, B banks, rows [lo, hi]" -> "C,B"
buf_spread() {
  sed -n "s/^$1: [0-9]* B over \([0-9]*\) channels, \([0-9]*\) banks.*/\1,\2/p" <<< "$2" | tail -1
}

status=0
for dram_buf in $DRAM_BUFS; do
  for size in $SIZES; do
    for ch in $CHANNELS; do
      for scheme in $SCHEMES; do
        out="$(ADDRESS_MAPPING_SCHEME="$scheme" GEMV_SIZE="$size" GEMV_NUM_CHANNELS="$ch" \
          GEMV_DRAM_BUF="$dram_buf" "$REPO_DIR/util/run-pytorch.sh" 2>&1)"
        if grep -q "PASSED" <<< "$out"; then
          result=PASSED
        elif grep -q "^total: " <<< "$out"; then
          result=FAILED
        else
          result=ERROR
          status=1
          echo "[Scheme$scheme, $size, $ch channels, dram_buf=$dram_buf] run failed:" >&2
          tail -5 <<< "$out" >&2
        fi

        row="$scheme,$size,$ch,$dram_buf"
        for phase in $PHASES; do
          row="$row,$(sed -n "s/^$phase: \([0-9]*\)$/\1/p" <<< "$out" | tail -1)"
        done
        w="$(buf_spread weight_buf "$out")"
        o="$(buf_spread output_buf "$out")"
        row="$row,${w:-,},${o:-,},$result"
        echo "$row" >> "$CSV"
        echo "$row" >&2
      done
    done
  done
done

echo
# the image has no column(1)
awk -F, '{ for (i = 1; i <= NF; i++) printf "%-13s", $i; print "" }' "$CSV"
exit $status
