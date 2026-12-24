.PHONY: setup lint types test check probe

setup:
	uv sync --locked

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

test:
	uv run pytest -q

check: lint types test

# feasibility check on a free Kaggle T4 (needs KAGGLE_API_TOKEN)
probe:
	uv run --group kaggle python scripts/kaggle_job.py probe --wait
