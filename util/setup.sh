#!/bin/bash

REPO_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_DIR=$REPO_DIR/../
REPO_DIR=$(realpath $REPO_DIR)

SIMPLE_SEMAPHORE=$REPO_DIR/third_party/PATCHED_PIM_PYTORCH

#######

# clone all git submodules
git submodule sync
git submodule update --init --recursive

# apply patch for third-parties
if [ ! -f ${SIMPLE_SEMAPHORE} ]; then
  $REPO_DIR/util/apply-patch.sh
  touch ${SIMPLE_SEMAPHORE}
fi

# install miniconda and create a new environment
if [ ! -d $REPO_DIR/miniconda3 ]; then
  mkdir -p $REPO_DIR/miniconda3;
  wget https://repo.anaconda.com/miniconda/Miniconda3-py310_25.1.1-0-Linux-x86_64.sh -O $REPO_DIR/miniconda3/miniconda.sh;
  bash $REPO_DIR/miniconda3/miniconda.sh -b -u -p $REPO_DIR/miniconda3;
  rm $REPO_DIR/miniconda3/miniconda.sh
  source $REPO_DIR/miniconda3/bin/activate
  conda create -y -n pim-pytorch python=3.10
fi

# copy our files into the pytorch directory
cp $REPO_DIR/src/yonsei.cpp $REPO_DIR/third_party/pytorch/aten/src/ATen/native
cp $REPO_DIR/src/yonsei.h $REPO_DIR/third_party/pytorch/aten/src/ATen/native

# copy the pim-sim files into the pytorch directory
mkdir -p $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim
cp $REPO_DIR/third_party/pim-sim/lib/*h $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim
cp $REPO_DIR/third_party/pim-sim/src/*cpp $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim
cp $REPO_DIR/third_party/pim-sim/src/*h $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim
cp $REPO_DIR/third_party/pim-sim/src/tests/*cpp $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim
cp $REPO_DIR/third_party/pim-sim/src/tests/*h $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim

# remove unnecessary files that cause compilation error
rm -f $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim/KernelTestCases.cpp
rm -f $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim/KernelTestCases.h
rm -f $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim/MainTest.cpp
rm -f $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim/MemTestCases.cpp
rm -f $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim/PIMBenchTestCases.cpp
rm -f $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim/PIMBenchTestCases.h
rm -f $REPO_DIR/third_party/pytorch/aten/src/ATen/native/pim-sim/TestCases.h
