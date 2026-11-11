# Reproduce the corrected chronological comparison and paired baseline.
.PHONY: help setup reproduce reproduce-check test

ifeq ($(OS),Windows_NT)
PYTHON ?= python
PY ?= .venv/Scripts/python.exe
else
PYTHON ?= python3
PY ?= .venv/bin/python
endif

OUTPUT ?= results/cicids2017/reproduction
CONFIG ?= configs/cicids2017-12h.yaml
RESUME ?= 0
OFFLINE ?= 0
CHECK_ONLY ?= 0
REPRO_FLAGS = $(if $(filter 1,$(RESUME)),--resume,) $(if $(filter 1,$(OFFLINE)),--offline,) $(if $(filter 1,$(CHECK_ONLY)),--check-only,)

help:
	@echo "make setup           - create .venv and install the recorded CUDA dependencies"
	@echo "make test            - run the automated tests"
	@echo "make reproduce-check - verify CUDA, dependency versions and existing input hashes"
	@echo "make reproduce       - download missing verified inputs and run all four methods"
	@echo "make reproduce RESUME=1 - continue an interrupted reproduction"
	@echo "Optional: OFFLINE=1 and OUTPUT=path"

setup:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install -r requirements-reproduce.txt

test:
	$(PY) -m pytest -q

reproduce-check:
	$(PY) -m scripts.reproduce --check-only --offline --config "$(CONFIG)"

reproduce:
	$(PY) -u -m scripts.reproduce --config "$(CONFIG)" --output-root "$(OUTPUT)" $(REPRO_FLAGS)
