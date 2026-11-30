# P3 MIA — current solution and experiment history

## Scope

This folder is the standalone solution, without HPC launchers, monitoring,
sharding, parameter sweeps or experiment bookkeeping. Preserve the original
`model/openbumas.py` and task formatting. Do not commit images, JSONL datasets,
model weights, caches or generated outputs. P1 and P2 are separate projects.
No platform submission or new compute is implied by editing this folder.

## Current solution

- `run.py`: load task data/models, extract features, apply the frozen calibrator,
  and write scores in the exact template order. No threshold/binary decision.
- `features.py`: original target Qwen FP32 and original base Qwen FP32, eager
  attention; frozen SigLIP BF16 and connector FP32. Plain text is stripped and
  followed by EOT, capped at 2048 input tokens. Caption input uses the original
  49 image positions and caption+EOT, capped at 256. Only caption labels enter
  photo loss. Token-head chunking at 32 preserves the executed scoring equations;
  it is memory management, not an experimental search.
- `mink.py`: Min-K%++ standardizes each observed next-token log probability by
  the vocabulary distribution's mean and standard deviation. Average the lowest
  floor(0.7 * number_of_scored_tokens) values. No epsilon or invalid-token dropping.
- `calibration.py` and `calibrator.json`: four text features, in order:
  Reference-based MIA (base mean NLL minus target mean NLL), Min-K%++ at 70%,
  log(1+used input tokens), and base mean NLL. A separate StandardScaler + logistic
  regression is fitted for each text category (forum, writer, podcast, research).
  Parameters: C=1, lbfgs, max_iter=2000, no class weighting. The checked-in artifact
  contains the full-known fitted parameters; inference does not refit them.
  Photos use negative conditional caption NLL, separately for photographer and
  web photo. Every category maps raw scores to its known-nonmember empirical
  midrank: (count_less + 0.5*count_equal)/N. Preserve ties and saturation at 0/1;
  these scores are not membership probabilities. No cross-category weights.

Known contains 3186 text records (506 members/2680 nonmembers) and 1814 photo
records (327/1487). Test contains 3270 texts and 1730 photos. Runtime should not
hardcode those counts. No test labels are available. The user reported **0.654**
on test for the final submission; public/private split is unspecified and this
is user feedback, not an independently verified metric.
Original final CSV SHA256:
`e8e91bc7c1a210a79385970a8181c40f6be5649588611b775b4057b2c6ecb10a`.
Frozen calibrator SHA256:
`349efaac6952c97df2b32a1730cf134cd42a9c3dd00a73e99ffef001f70ba0f8`.

## What has been tested (through 2026-11-30)

1. Reference-based MIA versus original Qwen and Min-K%++ separately on known
   texts, including a k=10..100% sweep and category breakdowns. Neither signal
   alone was uniformly best. Forum diagnostics examined length/base loss and
   token-level reference statistics; the retained model uses the four features
   above, not a fitted tokenwise-reference mixture.
2. Forum logistic regression: 54/91 true positives at 21/430 false positives
   (59.34% TPR) on source-heldout forum. Full-forum refit and transfer to other
   categories were examined, followed by category-specific calibration.
3. Nested source-group text validation: 5 outer folds (seed4101), 3 inner folds
   (seed4201), candidates Ref/Min-K++70/logistic. Pooled OOF: 337/506 TP (66.60%)
   at 132/2680 FP (4.93%), AUC0.91453. Prior exploration means this is internal
   validation, not untouched test evidence. Final models were refit on all known.
4. Photo caption-loss baseline: photographer16/72 TP (22.22%), web35/255
   (13.73%), pooled43/327 (13.15%), each at FPR<=5%. No caption truncation in known.
5. Image-position MaxRényi (alpha2,k70): TPR4.17% photographer,6.27% web,
   5.81% pooled. Caption Min-K++ with image context (k70):19.44%,9.80%,13.15%.
   Neither replaced the caption-loss baseline.
6. Joint internal validation, text OOF plus source-heldout photo ECDF:
   394/833 TP (47.30%),208/4167 FP (4.99%),AUC0.79527. These are internal OOF
   scores, not resubstitution metrics of the full-known fitted calibrator.
7. COMPASS official-code adaptation: 33 Gaussian noise levels,9 metric variants,
   11 k ratios. Calibration used324 reference nonmembers; evaluation1478 records
   (315 members/1163 nonmembers), excluding12 members sharing reference sources.
   Even optimistic posthoc best-of99 TPR was15% photographer,5.88% web,8.57%
   pooled. Caption loss on EXACTLY those IDs:20%,13.73%,13.02%. Different best
   variants per group; no single predeclared best COMPASS setting. Calibration
   can be confounded by reference-set distribution mismatch. This does not prove
   every COMPASS adaptation fails. It is not part of the submitted solution.

TPR is evaluated at FPR<=5% with whole score-tie groups, not interpolated ROC
points; AUC is secondary. Do not compare different evaluation subsets as if
identical, or describe full-known refit performance as heldout validation.
The proposed iterative dataset-inference/record-MIA elimination method remains
an untested idea. No shadow models or connector-only detector were used.

## Maintenance

Use uv, Hydra configuration and the existing typed functions. Keep changes
proportional; do not reintroduce cluster paths or experiment infrastructure.
Before changing numerics, compare against saved feature/score artifacts. CPU
replay can verify calibration without rerunning inference. This extraction does
not constitute a new full-model end-to-end validation on CPU or GPU.
