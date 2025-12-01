all:
	./util/setup.sh
	./util/build-pytorch.sh
	./util/build-pim-sim.sh

setup:
	./util/setup.sh

build-pytorch:
	./util/build-pytorch.sh

build-pim-sim:
	./util/build-pim-sim.sh

clean-pytorch:
	cd ./third_party/pytorch && rm -rf build/

clean-pim-sim:
	cd ./third_party/pim-sim && rm -rf bin/
	cd ./third_party/pim-sim && rm -rf libdramsim/
	cd ./third_party/pim-sim && rm -f .sconsign.dblite
	cd ./third_party/pim-sim && rm -f sim

run-pytorch:
	./util/run-pytorch.sh

run-pim-sim:
	./util/run-pim-sim.sh
