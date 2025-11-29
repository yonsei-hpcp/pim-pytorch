#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

#######

source $REPO_DIR/miniconda3/bin/activate
conda activate pim-pytorch
python -c "\
import torch;
m = torch.randn(4096, 1024);
print(m);
v = torch.randn(1024);
print(v);
print(\"cpu\", torch.mv(m, v));
print(\"pim\", torch.mv_yonsei(m, v));
"
