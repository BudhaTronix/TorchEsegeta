# TorchEsegeta

Interpretability and explainability pipeline for PyTorch-based classification and segmentation models.

This repository keeps the original method implementations intact and adds production-oriented tooling around them:
- stable CLI entrypoint
- minimal web UI
- reproducible Docker build
- dependency manifest
- automated tests for critical orchestration logic

## What Was Added (No Core Method Change)

The following changes are additive and do not modify the underlying attribution/explainability algorithms:
- `runner.py`: thin execution layer around existing `Pipeline` / `Pipeline_multi_process`
- `run_pipeline.py`: command-line entrypoint
- `ui_streamlit.py`: basic UI to trigger pipeline runs
- `requirements.txt`: pinned runtime dependencies
- `Dockerfile` + `.dockerignore`: containerized execution
- `tests/`: unit tests for runner, CLI, logger behavior, and GPU split config logic
- `utils.py`: logging reliability hardening (prevents duplicate file handlers across repeated runs)

## Project Entry Points

- Legacy direct scripts:
  - `pipeLine_tester.py`
  - `main.py` (legacy single-file runner)
- Recommended production entrypoints:
  - CLI: `run_pipeline.py`
  - UI: `ui_streamlit.py`

## Installation

### 1. Create environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Notes:
- Several methods are GPU-heavy; CUDA-enabled PyTorch is recommended for practical runs.
- `TorchRay` is installed from GitHub in `requirements.txt` because many methods import it directly.

## Run (CLI)

```bash
python run_pipeline.py --config cfg_Misc_Seg_2d.json --tag smoke_run --target 0
```

Common options:

```bash
python run_pipeline.py \
  --config cfg_Misc_class_3d.json \
  --tag experiment_001 \
  --target 0,1 \
  --output-path ./results \
  --checkpoint /path/to/checkpoint.pth \
  --multi-process
```

## Run (Basic UI)

```bash
streamlit run ui_streamlit.py
```

Then open the URL shown by Streamlit (typically `http://localhost:8501`).

The UI is intentionally minimal: config path + run arguments + execute button.

## Run With Docker

### Build

```bash
docker build -t torchesegeta:latest .
```

### Start UI container

```bash
docker run --rm -it -p 8501:8501 torchesegeta:latest
```

For GPU containers, run with NVIDIA runtime/toolkit as applicable in your environment.

## Tests

Run:

```bash
pytest -q
```

Current tests cover:
- target parsing and config resolution (`runner.py`)
- CLI success/failure paths (`run_pipeline.py`)
- non-duplicating file logger handler (`utils.get_logger`)
- GPU method split behavior in multi-process wrapper

## Configuration

Configuration files are JSON-driven (examples included):
- `cfg_Misc_Class_2d.json`
- `cfg_Misc_Seg_2d.json`
- `cfg_Misc_class_3d.json`
- `cfg_Misc_Seg_3d.json`

Important tags include:
- `model_nature`: `Classification` or `Segmentation`
- `is_3d`, `isDepthFirst`, `batch_dim_present`
- `patch_size`, `patch_overlap`
- `timeout_enabled`, `timeout_time`
- `methods` and `explain_methods` arrays

## Outputs and Logs

- Logs: `Log/AppLog_thread_<id>.log`
- Outputs: `<output_path>/<model_name>_<dataset>_<test_run>/...`
- Optional uncertainty metric CSV files are written when enabled in config.

## Known Operational Constraints

- Some default sample configs use environment-specific paths and GPU device IDs; update them for your system.
- Large models/methods can be slow or memory-intensive.
- If running CPU-only, some methods can be impractically slow.

## Troubleshooting

- `ModuleNotFoundError`: install missing dependencies via `requirements.txt`.
- `FileNotFoundError` for checkpoints/inputs: update paths in your config.
- CUDA device errors: adjust `device_id` values in config.
- Slow/timeout runs: reduce enabled methods and/or tune `timeout_time`.

## Credits

Original TorchEsegeta framework and methods:
- https://github.com/soumickmj/TorchEsegeta
- Paper: https://www.mdpi.com/2076-3417/12/4/1834
