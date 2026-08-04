PY ?= python3

.PHONY: help test unit integration security regression acceptance lint doctor clean

help:
	@echo "test            run the whole suite"
	@echo "unit            fast unit tests only"
	@echo "integration     cross-package integration tests"
	@echo "security        offline / isolation / secret-handling checks"
	@echo "regression      frozen-expectation regression tests"
	@echo "acceptance      the 60-minute release gate harness (long)"
	@echo "lint            ruff + format check (dev extras)"
	@echo "doctor          hardware diagnostics"

test:
	$(PY) -m pytest

unit:
	$(PY) -m pytest tests/unit

integration:
	$(PY) -m pytest tests/integration

security:
	$(PY) -m pytest tests/security

regression:
	$(PY) -m pytest tests/regression

acceptance:
	$(PY) -m pytest tests/acceptance -m acceptance

lint:
	$(PY) -m ruff check packages tests scripts
	$(PY) -m ruff format --check packages tests scripts

doctor:
	$(PY) -m jev_kit.cli doctor

clean:
	rm -rf .pytest_cache .ruff_cache artifacts bundles
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
