#!/bin/bash
#
# ADDRESS_MAPPING_SCHEME: address mapping scheme(s) to run with, e.g. "8" or "1 4 8"
#   (or "Scheme8"); one run per scheme. Unset: the scheme in the system ini.
# GEMV_SIZE, GEMV_NUM_CHANNELS, GEMV_DRAM_BUF: passed through to src/gemv.py and
#   libyonsei.

REPO_DIR="$(realpath "$(dirname "$0")/..")"
SYSTEM_INI="$REPO_DIR/third_party/pim-sim/system_hbm_64ch.ini"

#######

source "$REPO_DIR/miniconda3/etc/profile.d/conda.sh"
conda activate pim-pytorch

# libyonsei opens its ini files relative to the repo root
cd "$REPO_DIR"

run() {
  # line-buffered, so libyonsei's cycle counts print in order with gemv.py's output
  LD_LIBRARY_PATH="$REPO_DIR/libyonsei/build:$REPO_DIR/third_party/pim-sim/libdramsim" stdbuf -oL python -u "$REPO_DIR/src/gemv.py"
}

if [ -z "$ADDRESS_MAPPING_SCHEME" ]; then
  run
  exit
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

status=0
for scheme in $ADDRESS_MAPPING_SCHEME; do
  scheme="${scheme#Scheme}"
  if ! [[ "$scheme" =~ ^[1-8]$ ]]; then
    echo "unknown address mapping scheme: $scheme (expected 1-8)" >&2
    exit 1
  fi

  echo "===== Scheme$scheme ====="
  ini="$TMP_DIR/system_scheme$scheme.ini"
  sed "s/^ADDRESS_MAPPING_SCHEME=.*/ADDRESS_MAPPING_SCHEME=Scheme$scheme/" "$SYSTEM_INI" > "$ini"
  PIM_SYSTEM_INI="$ini" run || status=1
done
exit $status
