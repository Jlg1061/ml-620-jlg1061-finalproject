# One-command reproducibility. Run `make help` to see targets.
.PHONY: help setup reproduce smoke random-reference test lint clean

VENV := .venv
PY := $(VENV)/bin/python
CONFIG ?= config.yaml

help:
	@echo "make setup      - create .venv and install requirements"
	@echo "make reproduce  - run the experiment pipeline (after it is implemented)"
	@echo "make smoke      - run the bounded chronological implementation check"
	@echo "make random-reference - run the descriptive static random-split reference"
	@echo "make test       - run automated tests"
	@echo "make lint       - byte-compile Python source and tests"
	@echo "make clean      - remove generated Python and experiment artifacts"

setup:
	python3 -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

reproduce:
	$(PY) -m src.run --config $(CONFIG)

smoke:
	$(PY) -m src.run --config $(CONFIG) --mode smoke --budget 0.01

random-reference:
	$(PY) -m src.run --config $(CONFIG) --mode random-reference

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m py_compile src/*.py tests/*.py

clean:
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -f results/*.json results/*.png results/*.csv

