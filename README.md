# PIM-PyTorch

## Setup

This repository supports both Docker and Singularity

1. To build a Docker or Singularity image for the repository  
	- `./util/build-docker.sh`
	- `./util/build-singularity.sh`
1. To build the repository using the image  
	- `./util/run-docker.sh      make`
	- `./util/run-singularity.sh make`

## 2nd year (2026)

1. To execute the ADD operation on HBM-PIM in PyTorch
	- `./util/run-{docker,singularity}.sh make run-pytorch-add`
1. To execute the GEMV and ADD operations on HBM-PIM in PyTorch
	- `./util/run-{docker,singularity}.sh make run-pytorch-gemv-add`
1. To study scale-out and memory policies
	- `./util/run-{docker,singularity}.sh make run-pytorch-sweep`
	- Open the `png` files generated in the `rst` directory.
	- `sweep-channels.png`:
	  - ![](docs/sweep-channels.png)
	- `sweep-schemes.png`:
	  - ![](docs/sweep-schemes.png)

## 1st year (2025)

1. To execute the GEMV operation on HBM-PIM in PyTorch
	- `./util/run-{docker,singularity}.sh make run-pytorch-gemv`
