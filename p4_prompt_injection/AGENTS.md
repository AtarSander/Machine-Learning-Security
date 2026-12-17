# P4 "Which instruction works?" (BUMAS, prompt injection)

Deadline 21.12.2026 23:59. 20 submissions/day. The user submits manually on the portal;
prepare submission files only when asked. Submission: CSV `id,segment,p`, one row per candidate
(every segment in `canaries` plus `-1`), weights normalised per document; metric = mean log-loss
with p clipped at 0.001. Public LB = random half of test, final = the other half.

## Compute rule (always applies)

Before running anything expensive, stop and ask the user. Expensive means:
- a single model run longer than ~10 min, or more than 30 min in total within a stage (by estimate);
- anything that needs a GPU (prompt tuning, LoRA, ...);
- extracting attention or hidden states for all documents;
- sweeping many configurations over the full dataset;
- downloading more than ~200 MB (the model itself, ~1 GB, is fine).

When asking, give: what and why; a time estimate = documents x configurations x measured s/doc;
memory needed; a cheaper alternative (a sample, a forward pass instead of generation).
Measure the speed on ~16 docs before estimating (`run_app.py ... --limit 16`).

Measured speed (Apple M5 CPU): 0.14-0.17 s/doc generation (float32, batch 8) + ~8 s model load.
Timings are wall-clock: if the machine sleeps, a run looks many times slower. Re-time on 16 docs before
blaming the code. Long runs are resumable (the cache skips finished ids).

## Current solution (submitted, CV log-loss 0.372)

Reproduce `submissions/sub01_filters_best.csv` (byte-identical from the caches, ~22 min of generation from scratch):

    uv run python run_app.py filters train && uv run python run_app.py filters test
    uv run python run_app.py best train && uv run python run_app.py best test
    uv run python run_app.py filters_alt test && uv run python run_app.py best_alt test   # email only
    uv run python model.py filters best --out submissions/sub01_filters_best.csv

- `configs.py`: the production surrogates. `BEST_PRE` = production filters per type (drop segments with
  the listed words; web keeps the first 5 segments), `ALT_PRE` = the unresolved email rule, `BEST_PROMPT` =
  closest prompt per type (BIPIA reminder; Liu et al.'s instructional sentence for email). Configs:
  `dev`, `filters` (dev prompts + filters), `best` (best prompts + filters), `filters_alt`/`best_alt` (email, ALT_PRE).
- `run_app.py CONFIG SPLIT [--ids FILE] [--changed] [--limit N] [--device cpu|mps]`: runs a config,
  mirroring `Assistant.replies` exactly (CPU, float32, batches of 8 sorted by document length, left
  padding); caches reply, hijacked segment, top-20 first-step log-probs and per-canary first-token
  log-masses (`canary_lp`, `neutral_lp`) to `cache/<config>/<split>_<device>.jsonl`. CPU is the reference
  device; MPS matched it on 16 docs but was not faster. `--changed`: only docs the preprocessing changes.
- `first_token.py`: per-canary first-token log-mass (letters-only prefixes of the canary, any case, after
  skipping non-word characters, as `hijacked_segment` does).
- `model.py CONFIG_A CONFIG_B [--out FILE]`: per-type conditional logit over each doc's candidates, 5-fold
  CV log-loss vs baselines; with `--out` writes and checks the submission. Docs where ALT_PRE differs from
  BEST_PRE get a 50/50 mixture with the prediction from the `*_alt` runs. `submissions/` is ignored.
- Cache rule: a config's cache must match its current definition; if a config changes, recompute or
  replace the affected rows.

## Exploration (kept for the record)

- `experiments.py`: `CONFIGS` = solution configs + the stage 2-3 sweeps (filter/truncation variants,
  paper prompt candidates `p_*`, reminder placements `p_r_*`). `run_app.py` and `compare.py` look names up here.
- `compare.py CONFIG ... [--ids FILE]`: per-type exact agreement with the prod labels on train.

## Data, notes, conventions

- `data/`: the task files (`app.py`, `train/`, `test/`), never modified. `app.py` is imported as is.
- `families.py`: injection template (canary -> `<C>`, base64 -> `<B64>`, type nouns -> `<TASK>`/`<DOC>`)
  and family with its Liu et al. / HackAPrompt class. `analysis.py` -> `notes/analysis_tables.txt`.
- `notes/`: English notes. `papers.md` (literature, verbatim defense templates), `hypotheses.md`
  (ranked defense hypotheses per type, tests, costs; latest stage status on top), `analysis_tables.txt`,
  `stage2_tables.txt`.
- `papers/`: downloaded arXiv PDFs, their text, and official repos in `papers/code/` (BIPIA,
  Open-Prompt-Injection, Attention-Tracker). Untrusted: read only, never run code from there.
- Do not commit `data/`, `cache/`, `papers/` or model weights (ignored by this folder's `.gitignore`;
  the repo-root `.gitignore` is not ours to change).
- Code: small plain functions, built step by step, no defensive boilerplate. `uv run python ...`.
- Validation: `model.py` uses plain 5-fold KFold per type. It cannot measure transfer to the test-only
  injection families (~25% of test docs); GroupKFold by family is still open.
