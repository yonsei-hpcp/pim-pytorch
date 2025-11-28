SIMPLE_SEMAPHOR  = ./third_party/PATCHED_PIM_PYTORCH

all:
	./util/setup.sh
	./util/build-pytorch.sh
	./util/build-pim-sim.sh

build-pytorch:
	./util/setup.sh
	./util/build-pytorch.sh

build-pim-sim:
	./util/setup.sh
	./util/build-pim-sim.sh

clean-pim-sim:
	cd ./third_party/pim-sim && rm -rf bin/
	cd ./third_party/pim-sim && rm -rf libdramsim/
	cd ./third_party/pim-sim && rm -f .sconsign.dblite
	cd ./third_party/pim-sim && rm -f sim

run-pytorch:
	./util/run-pytorch.sh
