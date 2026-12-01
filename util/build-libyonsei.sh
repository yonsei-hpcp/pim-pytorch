#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

cd $REPO_DIR/libyonsei
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
