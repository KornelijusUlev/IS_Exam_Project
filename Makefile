# One command reproduces the main comparison:  make all            (reduced budget, configs/fast.json)
#                                              make all CONFIG=full (budget of the colloquium plan)
CONFIG ?= fast
PY = cd src && TONIOT_CONFIG=$(CONFIG) PYTHONHASHSEED=0 python3

all: prepare audit split test-data tune evaluate h2 test-models report

prepare:
	$(PY) clean.py
audit:
	$(PY) audit.py
split:
	$(PY) split.py
test-data:
	TONIOT_CONFIG=$(CONFIG) python3 -m pytest -q tests/test_data.py tests/test_split.py tests/test_metrics.py tests/test_units.py
tune:
	$(PY) tune.py S3
	$(PY) tune.py S1plus
	$(PY) tune.py S1
evaluate:
	$(PY) evaluate_final.py all
h2:
	$(PY) h2_challenge.py
test-models:
	TONIOT_CONFIG=$(CONFIG) python3 -m pytest -q tests
report:
	$(PY) report.py

.PHONY: all prepare audit split test-data tune evaluate h2 test-models report
