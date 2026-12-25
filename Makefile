all:
	./util/setup.sh
	./util/build-pim-sim.sh
	./util/build-libyonsei.sh
	./util/build-pytorch.sh

setup:
	./util/setup.sh

build-libyonsei:
	./util/build-libyonsei.sh

build-pim-sim:
	./util/build-pim-sim.sh

build-pytorch:
	./util/build-pytorch.sh

clean-pytorch:
	cd ./third_party/pytorch && rm -rf build/

clean-pim-sim:
	cd ./third_party/pim-sim && rm -rf bin/
	cd ./third_party/pim-sim && rm -rf libdramsim/
	cd ./third_party/pim-sim && rm -f .sconsign.dblite
	cd ./third_party/pim-sim && rm -f sim

run-pytorch-gemv:
	./util/run-pytorch-gemv.sh

run-pytorch-add:
	./util/run-pytorch-add.sh

run-pytorch-gemv-add:
	./util/run-pytorch-gemv-add.sh

run-pytorch-sweep:
	./util/sweep-channels.sh
	./util/sweep-schemes.sh
	./util/plot-sweeps.py

run-pim-sim:
	./util/run-pim-sim.sh
