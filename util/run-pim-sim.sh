#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

source $REPO_DIR/miniconda3/bin/activate
conda activate pim-pytorch

python $REPO_DIR/src/gemv.py
