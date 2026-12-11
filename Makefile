PYTHON ?= .venv/bin/python

.PHONY: setup data index cluster flaky eval demo all

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

data:
	PYTHONPATH=src $(PYTHON) scripts/build_dataset.py

index:
	PYTHONPATH=src $(PYTHON) scripts/build_index.py

cluster:
	PYTHONPATH=src $(PYTHON) -m ciscope.cluster

flaky:
	PYTHONPATH=src $(PYTHON) -m ciscope.flakiness

eval: cluster flaky
	PYTHONPATH=src $(PYTHON) -m ciscope.evaluate

demo:
	$(PYTHON) -m streamlit run app/streamlit_app.py

all: data index eval
