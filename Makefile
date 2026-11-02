.PHONY: setup data dataset run api ui mcp eval eval-smoke experiments test coverage lint format typecheck reproduce clean

setup:
	uv sync --all-groups

data:
	uv run python -m recipe_to_cart_agent.catalog.generator

dataset: data
	uv run python -m evals.build_dataset

run:
	uv run r2c plan --file examples/weeknight_chili.txt --store S02 --servings 6

api:
	uv run uvicorn recipe_to_cart_agent.api.app:app --reload --port 8000

ui:
	uv sync --all-groups --extra ui
	uv run streamlit run src/recipe_to_cart_agent/ui/app.py

mcp:
	uv run python -m recipe_to_cart_agent.mcp_server.server

eval:
	uv run python -m evals.run --suite all --agent agent --runs 3
	uv run python -m evals.run --suite all --agent fixed --runs 1
	uv run python -m evals.run --suite all --agent oracle --runs 1
	uv run python -m evals.run --suite all --agent null --runs 1
	uv run python -m evals.report

eval-smoke:
	uv run python -m evals.run --suite smoke --agent agent --runs 3 --gate

experiments:
	uv run python -m evals.experiments

test:
	uv run pytest

coverage:
	uv run pytest tests/test_pricing.py --cov=recipe_to_cart_agent.pricing --cov-report=term-missing --cov-fail-under=100

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src evals

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy src evals

reproduce: setup data test eval experiments

clean:
	rm -rf data/catalog data/traces .pytest_cache .ruff_cache .mypy_cache
