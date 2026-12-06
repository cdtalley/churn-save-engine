.PHONY: install test lint demo

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

demo:
	python -m churn_save run --out docs
