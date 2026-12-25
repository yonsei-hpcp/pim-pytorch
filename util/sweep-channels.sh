#!/bin/bash

REPO_DIR="$(realpath "$(dirname "$0")/..")"

CHANNELS="${SWEEP_CHANNELS:-1 2 4 8 16 32 64}"
SIZES="${SWEEP_SIZES:-1024x1024 4096x4096}"
CSV="${SWEEP_CSV:-$REPO_DIR/rst/sweep-channels.csv}"

PHASES="load_weight copy_weight run_PIM copy_result store_result total"

mkdir -p "$(dirname "$CSV")"
echo "size,channels,$(echo $PHASES | tr ' ' ','),result" > "$CSV"

status=0
for size in $SIZES; do
  for ch in $CHANNELS; do
    out="$(GEMV_SIZE="$size" GEMV_NUM_CHANNELS="$ch" "$REPO_DIR/util/run-pytorch-gemv.sh" 2>&1)"
    rc=$?
    # PASSED/FAILED is gemv.py's accuracy check, if it prints one; DONE means the run
    # finished without printing a verdict, so the accuracy is unchecked. ERROR means
    # the run itself died (e.g. torch fails to import outside the image), so show why
    if [ $rc -eq 0 ] && grep -q "PASSED" <<< "$out"; then
      result=PASSED
    elif [ $rc -eq 0 ] && grep -q "FAILED" <<< "$out"; then
      result=FAILED
      status=1
    elif [ $rc -eq 0 ] && grep -q "^total: " <<< "$out"; then
      result=DONE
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
