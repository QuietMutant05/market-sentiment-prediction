.PHONY: install test train serve
install:
	pip install -r requirements.txt
test:
	pytest -q
train:           ## download StockNet (git clone, ~650 MB), build features, train + evaluate all models
	python scripts/run_experiment.py --config configs/default.yaml --out results
serve:           ## sentiment scoring API on :8002
	uvicorn msp.api:app --app-dir src --port 8002
