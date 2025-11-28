#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

docker run -it --rm -v $REPO_DIR/third_party/pim-sim:$REPO_DIR/third_party/pim-sim ubuntu:22.04 bash -c "cd $REPO_DIR/third_party/pim-sim && rm -rf .sconsign.dblite bin/ libdramsim/ sim"
