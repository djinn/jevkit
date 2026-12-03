PY ?= python3
PATHSEP := :

# Same source layout the test suite uses (pythonpath in pyproject.toml), so that
# `make doctor` works in a checkout that was never `pip install`ed. An installed
# jevkit is found either way; this only adds the paths in front of it.
SRC_PATHS := packages/jevkit-contracts/src:packages/jevkit-bench/src:packages/jevkit/src
export PYTHONPATH := $(SRC_PATHS)$(if $(PYTHONPATH),$(PATHSEP)$(PYTHONPATH),)

.PHONY: help test unit integration security regression acceptance lint doctor clean

help:
	@echo "test            run the whole suite"
	@echo "unit            fast unit tests only"
	@echo "integration     cross-package integration tests"
	@echo "security        offline / isolation / secret-handling checks"
	@echo "regression      frozen-expectation regression tests"
	@echo "acceptance      the 60-minute release gate harness (long)"
	@echo "lint            ruff when installed, else the stdlib checks in scripts/"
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

# ruff is the intended linter and stays in the dev extras. It is not a runtime
# dependency, so a machine that cannot install it (an air-gapped one, for instance)
# falls back to the standard-library checks rather than to no lint at all.
lint:
	@if $(PY) -c "import ruff" >/dev/null 2>&1; then \
		echo "ruff is installed; running ruff"; \
		$(PY) -m ruff check packages tests scripts && \
		$(PY) -m ruff format --check packages tests scripts; \
	else \
		echo "ruff is not installed; running the standard-library checks"; \
		$(PY) scripts/check_style.py packages tests scripts; \
	fi

doctor:
	$(PY) -m jevkit.cli doctor

clean:
	rm -rf .pytest_cache .ruff_cache artifacts bundles
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
