#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

docker run -it --rm -v "$PWD:$PWD" --user "$(id -u):$(id -g)" -e HOME="$PWD" --workdir "$PWD" "$USER/pim-pytorch" "$@"
