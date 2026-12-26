# HF Free Spaces API (Zero AI Scanner)

Pure-Python scanner (uses **no AI**) that discovers currently `RUNNING` public Hugging Face **ZeroGPU** Gradio Spaces across **4 categories** (`image`, `video`, `audio`, `text`), ranks the highest-quality models at the top (`default`), and serves them via a local REST API.

## Quick Start

```bash
# 1. Scan & save discovered_spaces.json
python hf_space_finder.py

# 2. Start the local REST API on http://127.0.0.1:8080
python hf_space_finder.py --serve
```

## API Endpoints

| Endpoint | Description |
| :--- | :--- |
| `GET /best` | Top #1 default model + ranked fallbacks for all 4 categories |
| `GET /best?category=image\|video\|audio\|text` | Default #1 model + fallbacks for a single category |
| `GET /spaces` | Full ranked catalog across all categories |
| `GET /spaces?category=image\|video\|audio\|text` | Full ranked list for a single category |
| `GET /refresh` | Re-scan Hugging Face live and update `discovered_spaces.json` |

## Daily Auto-Update (GitHub Actions)

A GitHub Actions workflow (`.github/workflows/daily_scan.yml`) runs `hf_space_finder.py` automatically every day at `00:00 UTC` (and can also be triggered manually from the **Actions** tab) to keep `discovered_spaces.json` updated in this repository.

Raw JSON URL:
`https://raw.githubusercontent.com/harshmahilang7/hf-free-spaces-api/main/discovered_spaces.json`

## Optional: Direct Generation with Auto-Fallback

```bash
pip install -r requirements.txt
```

```python
from hf_space_finder import build_daily_catalog, run_with_fallback

catalog = build_daily_catalog()
result = run_with_fallback(catalog, "image", "A scenic mountain sunrise, 4k")
```
