#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

apptainer exec --home "$PWD" --pwd "$PWD" $REPO_DIR/pim-pytorch.sif "$@"
