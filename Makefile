PYTHON ?= python3
VENV_PYTHON ?= $(PYTHON)
HOST ?= 0.0.0.0
PORT ?= 8000

.PHONY: test run demo docker-build docker-up clean

test:
	PYTHONPATH=src $(VENV_PYTHON) -m unittest discover -s tests -v

run:
	PYTHONPATH=src HYBRID_RAG_CORPUS_AUTOLOAD_DIR=data/sample_corpus \
		$(VENV_PYTHON) -m uvicorn hybrid_rag.api.app:app --host $(HOST) --port $(PORT) --reload

demo:
	PYTHONPATH=src $(VENV_PYTHON) scripts/demo_rag.py

docker-build:
	docker build -t hybrid-rag-engine:latest .

docker-up:
	docker compose up --build

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache dist build *.egg-info
