.PHONY: setup setup-quiet install install-deps-quiet run run-venv clean test lint lint-fix format help check-uv install-uv check-deps

# Default target
all: setup run

# Check if uv is installed
check-uv:
	@which uv > /dev/null 2>&1 || (echo "uv not found. Installing uv..." && make install-uv)

# Install uv if not present
install-uv:
	@echo "Installing uv..."
	@curl -LsSf https://astral.sh/uv/install.sh | sh
	@echo "uv installed! You may need to restart your shell or run: source ~/.bashrc"
	@echo "Alternatively, you can run: export PATH=\"\$$HOME/.cargo/bin:\$$PATH\""

# Setup virtual environment and install dependencies
setup: check-uv
	@echo "Setting up project with uv sync..."
	uv sync --python 3.13
	@echo "Setup complete! Virtual environment and dependencies installed."

# Install dependencies only (sync without creating new venv)
install: check-uv
	@echo "Syncing dependencies..."
	uv sync

# Run the number recognition script (auto-setup if needed)
run: check-deps
	@echo "Running number recognition..."
	. .venv/bin/activate && python number_recognition.py

# Run with virtual environment activation (auto-setup if needed)
run-venv: check-deps
	@echo "Activating venv and running number recognition..."
	. .venv/bin/activate && python number_recognition.py

# Check dependencies and setup if needed
check-deps: check-uv
	@if [ ! -d ".venv" ]; then \
		echo "Virtual environment not found. Setting up..."; \
		make setup-quiet; \
	elif [ ! -f ".venv/pyvenv.cfg" ]; then \
		echo "Invalid virtual environment. Recreating..."; \
		rm -rf .venv; \
		make setup-quiet; \
	else \
		echo "Checking for dependency updates..."; \
		make install-deps-quiet; \
	fi

# Quiet setup (no extra output)
setup-quiet: check-uv
	@uv sync --python 3.13

# Install dependencies quietly
install-deps-quiet:
	@uv sync

# Clean up generated files
clean:
	@echo "Cleaning up..."
	rm -rf .venv/
	rm -rf __pycache__/
	rm -rf *.pyc
	rm -rf .pytest_cache/
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/

# Install dev dependencies and run tests
test:
	@echo "Syncing with dev dependencies..."
	uv sync --group dev
	@echo "Running tests..."
	uv run pytest

# Lint code with ruff
lint:
	@echo "Running ruff linter..."
	uv run ruff check number_recognition.py

# Fix linting issues automatically
lint-fix:
	@echo "Syncing dev dependencies..."
	uv sync --group dev
	@echo "Running ruff with auto-fix..."
	uv run ruff check --fix number_recognition.py

# Format code
format:
	@echo "Syncing dev dependencies..."
	uv sync --group dev
	@echo "Formatting code..."
	uv run black number_recognition.py

# Quick setup and run (most common use case)
quick: setup run

# Help target
help:
	@echo "Available targets:"
	@echo "  setup      - Create virtual environment and install dependencies (auto-installs uv if needed)"
	@echo "  install    - Install dependencies (assumes venv exists)"
	@echo "  install-uv - Install uv package manager"
	@echo "  check-uv   - Check if uv is installed, install if missing"
	@echo "  check-deps - Check and setup dependencies if needed"
	@echo "  run        - Run the number recognition script (auto-setup if needed)"
	@echo "  run-venv   - Activate venv and run script (auto-setup if needed)"
	@echo "  clean      - Remove virtual environment and cache files"
	@echo "  test       - Run tests"
	@echo "  lint       - Run ruff linter"
	@echo "  lint-fix   - Run ruff with auto-fix"
	@echo "  format     - Format code with black"
	@echo "  quick      - Setup and run (default)"
	@echo "  help       - Show this help message"
