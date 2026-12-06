This repository supports both Docker and Singularity

1. If there is no CUDA device, set the environment variable as below  
	`export CUDA_VISIBLE_DEVICES=-1`
1. To build a Docker or Singularity image for the repository  
	- `./util/build-docker.sh`
	- `./util/build-singularity.sh`
1. To build the repository using the image  
	- `./util/run-docker.sh      make`
	- `./util/run-singularity.sh make`
1. To execute Python  
	- `./util/run-docker.sh      make run-pytorch`
	- `./util/run-singularity.sh make run-pytorch`
