.PHONY: install collect process features cluster pipeline api dashboard test lint clean

# -----------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------
install:
	pip install -e ".[dev]"
	pre-commit install

# -----------------------------------------------------------------------
# Pipeline
# -----------------------------------------------------------------------
collect:
	python scripts/run_pipeline.py --step collect

process:
	python scripts/run_pipeline.py --step process

features:
	python scripts/run_pipeline.py --step features

cluster:
	python scripts/run_pipeline.py --step cluster

pipeline:
	python scripts/run_pipeline.py --step all

# -----------------------------------------------------------------------
# Serving
# -----------------------------------------------------------------------
api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	streamlit run src/dashboard/app.py --server.port 8501

# -----------------------------------------------------------------------
# Quality
# -----------------------------------------------------------------------
test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/
	mypy src/

format:
	ruff check --fix src/ tests/
	ruff format src/ tests/

# -----------------------------------------------------------------------
# Docker
# -----------------------------------------------------------------------
docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

# -----------------------------------------------------------------------
# Cleanup
# -----------------------------------------------------------------------
clean:
	rm -rf data/raw data/processed data/features
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
