#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

docker run -it --rm -v $PWD:$PWD --workdir $PWD $USER/pim-pytorch $*

# change the owner of the repository
docker run -it --rm -v $PWD:$PWD --workdir $PWD $USER/pim-pytorch bash -c "chown -R $(id -u $USER):$(id -g $USER) ./"
