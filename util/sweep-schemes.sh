#!/bin/bash

REPO_DIR="$(realpath "$(dirname "$0")/..")"

SCHEMES="${SWEEP_SCHEMES:-1 2 3 4 5 6 7 8}"
SIZES="${SWEEP_SIZES:-1024x1024 4096x4096}"
CHANNELS="${SWEEP_CHANNELS:-64}"
DRAM_BUFS="${SWEEP_DRAM_BUF:-0 1}"
CSV="${SWEEP_CSV:-$REPO_DIR/rst/sweep-schemes.csv}"

PHASES="load_weight copy_weight run_PIM copy_result store_result total"

mkdir -p "$(dirname "$CSV")"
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
          GEMV_DRAM_BUF="$dram_buf" "$REPO_DIR/util/run-pytorch-gemv.sh" 2>&1)"
        rc=$?
        # PASSED/FAILED is gemv.py's accuracy check, if it prints one; DONE means the
        # run finished without printing a verdict, so the accuracy is unchecked.
        # UNSUPPORTED means the scheme puts a DRAM buffer outside its rows (see
        # DRAMBuffer::check). ERROR means the run itself died, so show why
        if [ $rc -eq 0 ] && grep -q "PASSED" <<< "$out"; then
          result=PASSED
        elif [ $rc -eq 0 ] && grep -q "FAILED" <<< "$out"; then
          result=FAILED
          status=1
        elif [ $rc -eq 0 ] && grep -q "^total: " <<< "$out"; then
          result=DONE
        elif grep -q "bursts fall outside rows" <<< "$out"; then
          result=UNSUPPORTED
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
