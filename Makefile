SIMPLE_SEMAPHORE = ./third_party/pytorch/PATCHED_PIM_PYTORCH

all:
	# clone all git submodules
	git submodule sync
	git submodule update --init --recursive
	
	# apply patch for third-parties
	bash -c "if [ ! -f ${SIMPLE_SEMAPHORE} ]; then\
	  ./util/apply-patch.sh;\
	  touch ${SIMPLE_SEMAPHORE};\
	fi"
	
	# install miniconda and create a new environment
	bash -c "if [ ! -d ./miniconda3 ]; then\
	  mkdir -p ./miniconda3;\
	  wget https://repo.anaconda.com/miniconda/Miniconda3-py310_25.1.1-0-Linux-x86_64.sh -O ./miniconda3/miniconda.sh;\
	  bash ./miniconda3/miniconda.sh -b -u -p ./miniconda3;\
	  rm ./miniconda3/miniconda.sh;\
	  source ./miniconda3/bin/activate;\
	  conda create -y -n pim-pytorch python=3.10;\
	fi"
	
	# install dependencies to build pytorch
	bash -c "source ./miniconda3/bin/activate && conda activate pim-pytorch && cd ./third_party/pytorch && pip install --group dev"
	
	# install pytorch
	bash -c "source ./miniconda3/bin/activate && conda activate pim-pytorch && cd ./third_party/pytorch && export CMAKE_PREFIX_PATH=\"${PWD}/miniconda3/envs/pim-pytorch\" && python -m pip install --no-build-isolation -v -e ."

run:
	bash -c "source ./miniconda3/bin/activate && conda activate pim-pytorch && python"
