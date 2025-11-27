all:
	git submodule sync
	git submodule update --init --recursive
	docker build -t $(shell whoami)/pim-pytorch ./
	docker run -it --rm -v ${PWD}:${PWD} $(shell whoami)/pim-pytorch ${PWD}/run.sh
