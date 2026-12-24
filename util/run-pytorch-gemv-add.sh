#!/bin/bash

REPO_DIR="$(realpath "$(dirname "$0")/..")"

#######

source "$REPO_DIR/miniconda3/etc/profile.d/conda.sh"
conda activate pim-pytorch

# libyonsei opens its ini files relative to the repo root
cd "$REPO_DIR"

# line-buffered, so libyonsei's cycle counts print in order with gemv_add.py's output
LD_LIBRARY_PATH="$REPO_DIR/libyonsei/build:$REPO_DIR/third_party/pim-sim/libdramsim" stdbuf -oL python -u "$REPO_DIR/src/gemv_add.py"
