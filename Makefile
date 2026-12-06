.PHONY: setup lint format test train evaluate export app deploy

setup:
	uv sync --all-extras

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

train:
	uv run python -m emnist_ocr.train --model baseline

evaluate:
	uv run python -m emnist_ocr.evaluate

export:
	uv run python -m emnist_ocr.export

app:
	uv run python app/app.py

deploy:
	@echo "deploy: not implemented yet (Phase 8)" && exit 1
