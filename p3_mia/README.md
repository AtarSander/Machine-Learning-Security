# P3 membership inference

```bash
cd p3_mia
uv sync
uv run python run.py device=cuda:0 base_dir=/path/to/Qwen3-0.6B-Base
```

Provide the original task data under `data_dir` (default: current directory):
`test.jsonl`, `sample_submission.csv`, `images/`, and `model/` containing
`llm/`, `vision/` (including its config), and `connector.pt`.
`base_dir` must contain the original Qwen3-0.6B-Base model and tokenizer
(revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`). Weights/data are not included.
The supplied `model/openbumas.py` is unchanged.

The included `calibrator.json` was fitted on all available known records
(`fit_calibrator.py` rebuilds it from `data/known.jsonl` and the feature caches).
Scores combine per-category logistic models on one scale and use each record's
`source`: sources with no members in known are ranked last.
The command writes `scores.csv` and extracted `features.json` to `outputs/run_001`.
Use a new `output_dir` for each run. No training or platform upload is performed.
