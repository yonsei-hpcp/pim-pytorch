#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

# install dependencies to build pytorch
source $REPO_DIR/miniconda3/bin/activate
conda activate pim-pytorch

cd $REPO_DIR/third_party/pytorch
pip install --group dev

export CMAKE_PREFIX_PATH=$REPO_DIR"/miniconda3/envs/pim-pytorch"
python -m pip install --no-build-isolation -v -e .
