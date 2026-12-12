PY ?= python

.PHONY: install data run eval test
install:
	$(PY) -m pip install -r requirements.txt

data:                 ## regenerate the made-up data (deterministic)
	$(PY) scripts/make_data.py

run:                  ## run the 20 test cases
	$(PY) -m app.run --input data/cases.jsonl --output out

eval: run             ## run the 20 test cases and print the five metrics
	$(PY) eval/run_eval.py out

test:                 ## unit + robustness tests (use the offline mock LLM)
	$(PY) -m pytest -q
