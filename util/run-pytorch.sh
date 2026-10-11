#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

source $REPO_DIR/miniconda3/bin/activate
conda activate pim-pytorch

LD_LIBRARY_PATH="$REPO_DIR/libyonsei/build:$REPO_DIR/third_party/pim-sim/libdramsim" python $REPO_DIR/src/gemv.py
