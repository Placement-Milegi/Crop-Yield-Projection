.PHONY: help install run demo clean test metrics

help:
	@echo "================================"
	@echo "Crop Yield MLOps Pipeline"
	@echo "================================"
	@echo ""
	@echo "Available commands:"
	@echo "  make install   - Install dependencies"
	@echo "  make run       - Run complete pipeline"
	@echo "  make demo      - Run model demo"
	@echo "  make metrics   - Display model metrics"
	@echo "  make test      - Run all stages individually"
	@echo "  make clean     - Clean generated files"
	@echo ""

install:
	@echo "Installing dependencies..."
	pip install -r requirements.txt
	@echo "✓ Dependencies installed"

run:
	@echo "Running complete pipeline..."
	python main.py
	@echo "✓ Pipeline execution complete"

demo:
	@echo "Running model demo..."
	python demo.py
	@echo "✓ Demo complete"

metrics:
	@echo "================================"
	@echo "Model Performance Metrics"
	@echo "================================"
	@cat Reports/model_metrics.json 2>/dev/null || echo "Run 'make run' first"
	@echo ""

test:
	@echo "Running pipeline stages individually..."
	python SRC/01_load_data.py
	python SRC/02_preprocess.py
	python SRC/03_train.py
	python SRC/04_evaluate.py
	python SRC/05_select_best_model.py
	@echo "✓ All stages executed successfully"

clean:
	@echo "Cleaning generated files..."
	rm -rf Data/raw_data.csv Data/Train/ Data/Test/
	rm -rf Models/*.pkl
	rm -rf Reports/*.json Reports/*.csv Reports/*.png Reports/*.txt
	rm -rf Logs/*.log
	@echo "✓ Cleanup complete"

quickstart: install run demo
	@echo "✓ Quickstart complete!"
