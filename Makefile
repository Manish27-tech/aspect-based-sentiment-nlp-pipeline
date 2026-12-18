.PHONY: install train smoke test serve clean

install:
	python -m pip install -r requirements.txt

train:
	python scripts/train.py

smoke:
	python scripts/smoke.py

test:
	pytest -q

serve:
	PYTHONPATH=src python -m absa.cli serve

clean:
	rm -rf data/model data/*.json .pytest_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
