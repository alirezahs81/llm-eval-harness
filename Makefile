.PHONY: install test lint run-example redteam

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

run-example:
	llm-eval evaluate examples/rag_support_cases.yaml --output-dir reports

redteam:
	llm-eval redteam examples/redteam_cases.yaml --output-dir reports
