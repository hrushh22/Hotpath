.PHONY: setup lint types test readme check site probe

setup:
	uv sync --locked

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

test:
	uv run pytest -q

# the numbers in README.md must come from results/
readme:
	uv run python -m hotpath.publish readme --check

check: lint types test readme

site:
	uv run python -m hotpath.publish site
	uv run python -m http.server 8000 --directory site

# feasibility check on a free Kaggle T4 (needs KAGGLE_API_TOKEN)
probe:
	uv run --group kaggle python scripts/kaggle_job.py probe --wait
