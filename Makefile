# BeladyNet build and pipeline. `make all` regenerates every result, figure and the README.
#   make all     traces -> simulate -> dataset -> train -> eval -> explore -> figures -> README
#   make test    C++ tests (GoogleTest) + Python tests (pytest) + lint (ruff)
#   make demo    Streamlit dashboard on http://localhost:8501
# On Windows with Smart App Control, run everything in Docker: scripts/docker_dev.sh make all

PYTHON ?= python
BUILD  ?= build
JOBS   ?= $(shell nproc 2>/dev/null || echo 4)
GENERATOR := $(if $(shell command -v ninja 2>/dev/null),-G Ninja,)
CLI    := $(PYTHON) -m beladynet.cli
export BELADYNET_BIN_DIR ?= $(CURDIR)/$(BUILD)/bin

.PHONY: all build traces simulate dataset train evaluate explore figures readme \
        test test-cpp test-py lint format demo clean docker-build docker-demo

all: build
	$(CLI) all

build:
	cmake -S . -B $(BUILD) $(GENERATOR) -DCMAKE_BUILD_TYPE=Release -DBELADYNET_BUILD_TESTS=ON
	cmake --build $(BUILD) -j $(JOBS)

traces: build
	$(CLI) trace

simulate: build
	$(CLI) simulate

dataset: build
	$(CLI) dataset

train:
	$(CLI) train

evaluate: build
	$(CLI) eval

explore: build
	$(CLI) explore

figures:
	$(CLI) figures

readme:
	$(CLI) readme

test: test-cpp test-py lint

test-cpp: build
	cd $(BUILD) && ctest --output-on-failure -j $(JOBS)

test-py: build
	$(PYTHON) -m pytest -q

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

demo: build
	@test -n "$$(ls data/traces/*.trc 2>/dev/null)" || $(CLI) trace
	streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true

# Removes the build tree and generated data (traces, datasets, caches); keeps results/ and models/.
clean:
	@test -n "$(BUILD)" && test "$(BUILD)" != "/" && cmake -E rm -rf -- "$(BUILD)"
	cmake -E rm -rf -- data/traces data/datasets data/dse data/ablation data/checkpoints

docker-build:
	docker build -t beladynet .

docker-demo: docker-build
	docker run --rm -it -p 8501:8501 beladynet bash -c "make all && make demo"
