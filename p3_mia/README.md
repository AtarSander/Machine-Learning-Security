# P3 membership inference

```bash
cd p3_mia
uv sync
uv run python run.py device=cuda:0 base_dir=/path/to/Qwen3-0.6B-Base
```

Provide the original task data under `data_dir` (default: current directory):
`test.jsonl`, `sample_submission.csv`, `images/`, and `model/` containing
`llm/`, `vision/` (including its config), `connector.pt` and `reference.pt`.
`reference.pt` is our own reference connector for the photo scores: train it with
`hpc_run.sh` (public COCO data) and copy `results/reference.pt` to `model/`.
`base_dir` must contain the original Qwen3-0.6B-Base model and tokenizer
(revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`). Weights/data are not included.
The supplied `model/openbumas.py` is unchanged.

The included `calibrator.json` was fitted on all available known records
(`fit_calibrator.py` refits the forum model with a zlib-ratio feature; photos are
scored by target caption loss / reference caption loss). A record's score also uses
the other records of its `source`, so score the whole `test.jsonl` in one run.
The command writes `scores.csv` and extracted `features.json` to `outputs/run_001`.
Use a new `output_dir` for each run. No training or platform upload is performed.
