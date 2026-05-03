# mind-mapper

A clean checkpoint of our work adapting Meta's TRIBE v2 brain encoding model to run on Apple Silicon and adding ROI analysis tooling.

## What we did

- Got TRIBE v2 running end-to-end on an Apple Silicon Mac (MPS backend), fixing 13 dependency and runtime errors across torch, WhisperX, feature extractors, and multiprocessing
- Added `roi_analysis.py`: extracts per-region timeseries from model predictions, ranks all 360 HCP-MMP1 parcels by mean activation, and plots results coloured by cognitive group
- `tribe_sample.py` demonstrates the full pipeline: text input -> TTS -> transcription -> brain activity predictions -> ROI ranking -> surface visualisation

## Requirements

- Python 3.11
- `pip install -e ".[plotting]"` inside the repo
- `brew install uv ffmpeg` (for WhisperX transcription)
- A HuggingFace token with access to `facebook/tribev2` and `meta-llama/Llama-3.2-3B`

## Running

```bash
cp .env.example .env
# edit .env and fill in your HF_TOKEN
python tribev2/tribe_sample.py
```

Outputs written to `./cache/`: region ranking CSV, ROI timeseries CSV, bar chart PNG, and brain surface plot PNG.
