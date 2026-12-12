.PHONY: install data train serve test lint docker up down loadtest compare

install:
	pip install -e ".[dev,tracking]"

data:
	python scripts/download_data.py

train:
	python -m app.ml.train --data data/raw/train.csv --output artifacts --mlflow

serve:
	LOG_FORMAT=text uvicorn app.main:app --reload

test:
	pytest

lint:
	ruff check . && ruff format --check .

docker:
	docker build -t titanic-prediction:latest .

up:
	docker compose up --build -d

down:
	docker compose down

loadtest:
	python scripts/load_test.py --duration 60s

compare:
	python scripts/compare_models.py --data data/raw/train.csv
