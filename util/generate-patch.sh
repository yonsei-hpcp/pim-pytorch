#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

cd $REPO_DIR/third_party/pytorch
git diff ./ > ../../patch/pytorch.patch

cd $REPO_DIR/third_party/pim-sim
git diff ./ > ../../patch/pim-sim.patch
