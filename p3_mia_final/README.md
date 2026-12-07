# P3 membership inference

Score the entire test set in one run. The frozen calibrators and forum token statistics are included.

## From models and images

Extract the original task data into one directory containing `test.jsonl`, `known.jsonl`, `sample_submission.csv`, `images/` and `model/` (including `vision/config.json`). Provide the original Qwen3-0.6B-Base checkpoint at revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` and the fitted reference connector `reference.pt`. The latter is the existing P3 Watson reference connector. Only photo IDs, owner IDs and image paths are used from `known.jsonl` to reproduce the original same-photographer sampling pool.

From this directory run:

```bash
uv sync --extra models
uv run --extra models python run.py data_dir=/path/to/task base_dir=/path/to/Qwen3-0.6B-Base reference_path=/path/to/reference.pt device=cuda:0 output=scores.csv
```

## From cached model measurements on CPU

For the project's existing caches, set `DATA` to the task directory and `RESULTS` to the directory containing the four result folders below. Use a fresh output filename.

```bash
uv sync
uv run python run.py cached=true data_dir="$DATA" \
  cache.text="$RESULTS/p3-photo-ideas/text_features.json" \
  cache.photos="$RESULTS/p3-watson/photo_ref.json" \
  cache.views="$RESULTS/p3-photo-ideas/photo_signals.json" \
  cache.forum="$RESULTS/p3-ez-mia-forum/test/cache/ez.json" \
  output=scores.csv
```

The scorer blends record and source evidence within each category. It then reorders forum posts using token-level evidence and photographer images using paired caption/image features. The output contains `id,score` in template order. The CPU command reproduces the submitted 0.814 CSV (SHA-256 `9f19fb3e14b875cc338ad18712c4028cf7809e724422e95e100c2a422a85d0d3`).

`openbumas.py` is the original task loader. Text features use [Min-K%++](https://github.com/zjysteven/mink-plus-plus), adapted from commit `5596c65dd7d5ca767c0efa80cbebf76f2e56d0a2`; its license is in `MINK_LICENSE`.
