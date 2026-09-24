We use Docker for this repository.

1. If there is no CUDA device, set the environment variable as below  
	`export CUDA_VISIBLE_DEVICES=-1`
1. To build a Docker image for the repository  
	`./util/build-docker.sh`
1. To build the repository using the image  
	`./util/run-docker.sh make`
1. To execute Python  
	`./util/run-docker.sh make run-pytorch`
