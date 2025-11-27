FROM ubuntu:22.04

# install packages
RUN apt update && apt upgrade -y
RUN apt install -y cmake g++ git libgtest-dev scons vim wget

# copy the pytorch directory from host-side to image-side
COPY ./third_party/pytorch /root/pytorch

# change the working directory into the pytorch directory
WORKDIR /root/pytorch

# install miniconda
RUN mkdir -p /root/miniconda3
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-py310_25.1.1-0-Linux-x86_64.sh -O /root/miniconda3/miniconda.sh
RUN bash /root/miniconda3/miniconda.sh -b -u -p /root/miniconda3
RUN rm /root/miniconda3/miniconda.sh

# create a new environment
RUN bash -c "source /root/miniconda3/bin/activate && conda create -y -n pim-pytorch python=3.10 && conda activate pim-pytorch"

# install dependencies to build pytorch
RUN bash -c "source /root/miniconda3/bin/activate && conda activate pim-pytorch && pip install --group dev"
RUN bash -c "source /root/miniconda3/bin/activate && conda activate pim-pytorch && pip install mkl-static mkl-include"

# install pytorch
ENV CMAKE_PREFIX_PATH="/root/miniconda3/envs/pim-pytorch":
RUN bash -c "source /root/miniconda3/bin/activate && conda activate pim-pytorch && python -m pip install --no-build-isolation -v -e ."

# add conda initalization scripts to `.bashrc`
RUN echo "source /root/miniconda3/bin/activate" >> /root/.bashrc
RUN echo "conda activate pim-pytorch" >> /root/.bashrc

# copy the pim-sim directory from host-side to image-side
COPY ./third_party/pim-sim /root/pim-sim

# change the working directory into the pim-sim directory
WORKDIR /root/pim-sim

# build pim-sim
RUN bash -c "source /root/miniconda3/bin/activate && scons"

# set the default working directory to root's home directory
WORKDIR /root

ENTRYPOINT ["bash", "-c"]
