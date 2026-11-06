#!/bin/bash

REPO_DIR="$(realpath "$(dirname "$0")/..")"

#######

source "$REPO_DIR/miniconda3/etc/profile.d/conda.sh"
conda activate pim-pytorch

LD_LIBRARY_PATH="$REPO_DIR/libyonsei/build:$REPO_DIR/third_party/pim-sim/libdramsim" python "$REPO_DIR/src/gemv.py"
