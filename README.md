# Delta Force Trading Bot - Number Recognition

A Python script to identify numbers in game assets using template matching.

## Setup with uv

1. Install uv if you haven't already:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Create and activate virtual environment:

```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:

```bash
uv pip install -e .
```

## Usage

Run the number recognition script:

```bash
python number_recognition.py
```

Or use the installed script:

```bash
recognize-numbers
```

## How it works

The script uses OpenCV template matching to identify digits (0-9) in the `full.png` image by comparing against individual digit templates in the assets folder. It outputs the recognized number without commas.

## Files

- `assets/full.png` - The full image containing numbers to recognize
- `assets/0.png` to `assets/9.png` - Individual digit templates
- `assets/comma.png` - Comma separator template (not used in final output)
- `number_recognition.py` - Main recognition script
