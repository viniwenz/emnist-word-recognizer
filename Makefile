.PHONY: setup lint format test train train-improved evaluate export app space deploy

MODEL ?= baseline
FINAL_MODEL ?= improved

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

train-improved:
	uv run python -m emnist_ocr.train --model improved --augment --reduce-lr --patience 5 --epochs 40

evaluate:
	uv run python -m emnist_ocr.evaluate --model $(MODEL)

export:
	uv run python -m emnist_ocr.export --model $(FINAL_MODEL)

app:
	uv run python app/app.py

SPACE ?= viniwenz/emnist-word-recognizer
SPACE_DIR ?= build/space

space:
	uv run python scripts/build_space.py $(SPACE_DIR)

deploy: space
	hf upload $(SPACE) $(SPACE_DIR) . --repo-type=space --delete="*" \
		--commit-message="Deploy $$(git rev-parse --short HEAD)"
