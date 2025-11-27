FROM ubuntu:22.04

RUN apt update && apt upgrade -y
RUN apt install -y cmake git g++ unzip python3 wget

COPY ./third_party/pytorch /root/pytorch

WORKDIR /root/pytorch

RUN mkdir -p /root/miniconda3
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-py310_25.1.1-0-Linux-x86_64.sh -O /root/miniconda3/miniconda.sh
RUN bash /root/miniconda3/miniconda.sh -b -u -p /root/miniconda3
RUN rm /root/miniconda3/miniconda.sh

RUN bash -c "source /root/miniconda3/bin/activate && conda create -y -n pim-pytorch python=3.10 && conda activate pim-pytorch"

RUN bash -c "source /root/miniconda3/bin/activate && conda activate pim-pytorch && pip install --group dev"
RUN bash -c "source /root/miniconda3/bin/activate && conda activate pim-pytorch && pip install mkl-static mkl-include"

ENV CMAKE_PREFIX_PATH="/root/miniconda3/envs/pim-pytorch":
RUN bash -c "source /root/miniconda3/bin/activate && conda activate pim-pytorch && python -m pip install --no-build-isolation -v -e ."

WORKDIR /root

ENTRYPOINT ["bash"]
