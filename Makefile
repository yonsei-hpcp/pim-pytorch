build:
	git submodule sync
	git submodule update --init --recursive
	./util/apply-patch.sh
	docker build -t $(shell whoami)/pim-pytorch ./
	
run:
	docker run -it --rm -v ${PWD}:${PWD} $(shell whoami)/pim-pytorch "\
	source /root/miniconda3/bin/activate;\
	conda activate pim-pytorch;\
	python ${PWD}/src/gemv.py"

run-bash:
	docker run -it --rm -v ${PWD}:${PWD} $(shell whoami)/pim-pytorch bash
