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
	./util/clean-pim-sim.sh

run-pytorch:
	./util/run-pytorch.sh
