#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

docker run -it --rm -v $REPO_DIR/third_party/pim-sim:$REPO_DIR/third_party/pim-sim ubuntu:22.04 bash -c "apt update && apt upgrade -y && apt install -y g++ libgtest-dev scons && cd $REPO_DIR/third_party/pim-sim && scons && chown -R $(id -u $USER):$(id -g $USER) ./"
