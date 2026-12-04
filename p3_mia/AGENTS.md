# P3 MIA — current solution and experiment history

## Scope

This folder is the standalone solution plus one photo experiment, without
monitoring, sharding, parameter sweeps or experiment bookkeeping. The only HPC
launcher is `hpc_run.sh`, requested by the user. Preserve the original
`model/openbumas.py` and task formatting. Do not commit images, JSONL datasets,
model weights, caches or generated outputs. P1 and P2 are separate projects.
No platform submission or new compute is implied by editing this folder.

## File layout and pipeline (2026-12-03)

Status: the solution is run_008, **0.754** on test (2026-12-04), best so far. It is
run_007 (0.662) plus evidence shared within a source, see "Evidence shared within a
source". run_007 is run_005 (0.654) with photos scored against a reference model R after
Watson et al. 2022. Not pursued: run_006 and tricks that use the known labels of a source.

Submission, from scratch on a GPU: `run.py` (with `config.yaml`) ->
`features.py`, `mink.py` -> `calibration.py` with `calibrator.json` -> `scores.csv`.

It needs R's connector, `model/reference.pt` (`reference_path` in the config).

Submission, from the caches on a CPU: `photo_signals.py cache/photo_ref.json
--reference model/reference.pt` and `text_cache.py` fill the caches;
`fit_calibrator.py` refits the forum model and all nonmember scores in
`calibrator.json`; `score_cached.py OUT` writes `OUT/scores.csv`. This reproduces
run_008 byte-for-byte. Commit cabf090 reproduces run_007, commit 5ea122a run_005.
Score the whole test file at once: a record's score depends on its source's others.
`cache/photo_signals.json` (T and B only) is no longer read.

R: `train_reference.py` -> `results/reference.pt` (copied to `model/`), then
`photo_signals.py` and `photo_eval.py`. `hpc_run.sh` runs all three. Details under
"Reference model for photos".

`model/openbumas.py` is the task's file, unchanged. Not in git: `data/`,
`images/`, model weights, `cache/`, `results/`, `outputs/`.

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
- `calibration.py` and `calibrator.json`: the 0.654 submission's calibrator
  (schema 1, restored from commit d58c2ed on 2026-12-02) plus one change. Four
  text features, in order: Reference-based MIA (base mean NLL minus target mean
  NLL), Min-K%++ at 70%, log(1+used input tokens), and base mean NLL. A separate
  StandardScaler + logistic regression per text category (forum, writer, podcast,
  research); C=1, lbfgs, max_iter=2000, no class weighting; full-known fits.
  Change: the forum model uses a 5th feature, `zlib_ratio` (Carlini et al. 2021:
  target mean NLL * used tokens / zlib bytes of the stripped text), via a
  per-group `features` list; the other groups keep the four. Photos use
  -L_img / L_R, target caption NLL over R's caption NLL on the same photo
  (run_007; -L_img alone up to run_005), separately for photographer and web
  photo. Every
  category maps raw scores to its known-nonmember empirical midrank:
  (count_less + 0.5*count_equal)/N, which produces ties (about 1,680 distinct
  test scores); these are not membership probabilities. Since run_008 the raw score is
  `calibration.evidence`: the average of the record's own value (text: logit of the
  model; photo: -L_img / L_R) and the mean over its source's scored records.
- `fit_calibrator.py`: refits the forum model with `zlib_ratio` from the caches and
  sets every category's `nonmember_scores` to `calibration.evidence` of its known
  nonmembers. `score_cached.py OUT` writes a submission from the caches. The
  run_006 option (`flagged_sources`
  in the calibrator, `--flag-photographers`) was removed on 2026-12-03; its code
  is in commit 7b9cc23.
  The schema-2/3 source handling (runs 002-004) is superseded; its code is in
  commit d617815 and copied in `outputs/run_003/`.

Known contains 3186 text records (506 members/2680 nonmembers) and 1814 photo
records (327/1487). Test contains 3270 texts and 1730 photos. Runtime should not
hardcode those counts. No test labels are available. The user reported **0.654**
on test for the final submission; public/private split is unspecified and this
is user feedback, not an independently verified metric. That submission used
the schema-1 calibrator (per-category midrank, no source information).
Original final CSV SHA256:
`e8e91bc7c1a210a79385970a8181c40f6be5649588611b775b4057b2c6ecb10a`.
Schema-1 calibrator SHA256:
`349efaac6952c97df2b32a1730cf134cd42a9c3dd00a73e99ffef001f70ba0f8`.
Test scores so far: schema 1 0.654; run_002 (schema 2) 0.414; run_003
(schema 3) 0.642; run_005 (schema 1 + forum zlib) **0.654**, beats the
baseline on the private part, same as schema 1: the forum zlib gain seen on
known (+0.028 forum TPR, about +0.5-1 pooled) is not visible on test.
run_007 (photos by -L_img / L_R) **0.662**, beats the baseline on the private part:
see "run_007" below. run_008 (evidence shared within a source) **0.754**, beats the
baseline on the private part: best scored submission and the checked-in calibrator.
Previous best (2026-12-02): `outputs/run_005/scores.csv` = schema 1 + forum zlib, SHA256
`6aa92815faa1c34df32d5eb3dfef217e6333ba7e905f9941b823b0a5fa921a60`; calibrator
SHA256 `438440894dfb6aaf0ebe267f5a264bcf57287da2dbfcdf65c3fc53d677186af0`.
Not pursued, never uploaded: `outputs/run_006/scores.csv` =
run_005 + the 168 test photos of the 12 photographers with members in known
ranked above all records (`flagged_sources` in the photographer group; score =
midrank + 1, so their order is kept). In run_005 these photos sat at median
rank 1,485 (51 in the top 1,000). Label-free estimates of their member share:
~100% from mean caption loss (3.369 vs known members 3.374), ~92% from the
share above the known-nonmember 95th percentile (29.2% in test vs ~31% for
known members, 5% for nonmembers). Only those 168 scores differ from run_005.
SHA256 `c80eb5ca33bc383072be2bfa5bbadbbe1e9ad9640ced5977d3c32cdd0d6919d4`;
calibrator `fd882841f7e32fa9b96366618f75177682edf106e781a493d17efcda0692f746`.
Rebuilding schema 1 from the caches is not byte-identical to the original CSV
(the photo cache recomputes caption NLL without 32-token head chunking; the
original CSV is not in the repo, so rankings could not be compared). Against
that rebuild, run_005 changes only forum scores (1,229 of 1,270 records; rank
correlation 0.994 within forum).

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

## Photo improvement work (2026-12-01 to 2026-12-02, finished)

History of the experiments before the reference model. Outcome: per photo only
the caption loss carries signal, and the source-based tricks are not pursued.
Source handling via known labels failed on test (0.414); test-based text flags
with the probability scale and photographer layer gave 0.642; zlib for forum
gave no visible change. The numbers below stay valid, but most of the code that
produced them was removed on 2026-12-03 (last version: commit 7b9cc23):

- `photo_signals.py` now keeps only the per-token caption log-probs `img` (T with
  the photo), `gray` (T with a uniform mid-gray image) and `base` (B, caption +
  EOT only; one token fewer, the first has no context). Removed signals: `noimg`
  (the image-pad tokens dropped), `rank`, `aug` (flip, crop, 8 px shift), `other`
  (pairing contrast: the caption with 5 other images), `neigh_t`/`neigh_b`
  (edited captions), `grad` (gradient norms), `image_norm`. The existing
  `cache/photo_signals.json` still holds them; the code ignores them.
- `photo_eval.py`: the features and reports of those signals and the photographer
  source layer were removed. `tpr_at`, the grouped OOF logistic regression and
  the loader stayed.
- `pooled_eval.py` (step 5: pooled TPR, midrank vs probability, push-down) was
  deleted, as was the unused first-round cache `cache/photo_tokens.json`.
- `features.py`: the `source` fields were dropped; nothing used them anymore.
- `text_cache.py` is unchanged: it runs the submission's own
  `run.extract_features` with `config.yaml` on all known + test texts and writes
  `cache/text_features.json`.

Membership is decided per source:

- photographer, writer, research group: the same 60 sources are in known and
  test (14 test records each). In known, 12 sources have members, exactly 6 of 14
  each; the other 48 (40 with 8 known records, 8 with 14) have none.
- podcast: the same 40 sources; 8 have members, exactly 4 of 9 each.
- web photo, forum post: one record per source; test sources are disjoint.

So roughly 2,270 test records come from sources with no known members.

Known photographers, TPR@5%FPR: caption loss 20.8%; member-source flag with
random order inside flagged sources 28.8%; flag + raw caption loss 36.1%;
flag + caption loss minus the source's mean over its known photos 55.6%.
Label-free check on test: ranking the 60 photographers by mean test caption loss
puts the 12 known-member photographers at ranks 1,2,3,4,7,8,9,12,21,24,25,46,
so the same sources very likely carry the test members. It cannot show that the
other 48 have no test members.

Task README (training-stage section, as shared by the user): no rule on how
known.jsonl may be used, and no restriction on source-level reasoning. The task
is framed as an audit for data owners (writers, research groups, podcasts,
photographers, plus single-record forum/web authors), which matches per-source
membership. The README's data section states that known.jsonl carries `member`
labels and that owner collections (writer, research group, podcast,
photographer) have records in both known and test under the same `source`
value; forum/web records each have their own source. So using known labels per
source in test is by design and allowed. Not stated: that a source with no
known members has none in test; pushing such sources down rests on observation.
Relevant training facts: S2 trained only the connector, on
public photos; S3 trained connector + LLM on public and OpenBUMAS photos, each
seen exactly once, loss on the caption only; S1 texts were seen once, packed into
2048-token chunks. Since T's connector was co-trained with T's LLM in S3, it does
not fit B's LLM, which explains why H fails as a reference (step 1).

### Steps 1-4 results (known, TPR@5%FPR, OOF by source)

Step 1. Recomputed L_img matches the earlier caption-loss values (mean abs diff
0.001, max 0.017). The hybrid H fails its sanity check: mean L_hyb 5.171 >
mean L_base 5.106, so T's connector output does not help B's LLM; H is dropped
from the combination. Member/nonmember means on known:

| quantity | photographer mem / non | web mem / non |
|---|---|---|
| L_img | 3.374 / 3.663 | 3.268 / 3.440 |
| L_noimg | 3.868 / 4.078 | 4.540 / 4.666 |
| L_gray | 3.514 / 3.773 | 3.782 / 3.944 |
| L_base | 5.073 / 5.029 | 5.117 / 5.180 |
| L_hyb | 5.319 / 5.273 | 5.102 / 5.109 |

Step 2 (single features each through a 1-feature LR, GroupKFold(5) by source;
combination = L_img, L_gray, L_base, log length, top-k noimg-vs-base diffs; no H.
The current photo_eval.py uses the team's shuffled folds instead, so reruns can
differ by fold noise):

| score | photographer | web photo |
|---|---|---|
| -L_img (current submission) | 0.208 | 0.137 |
| best single: L_img (pg), L_img (web) | 0.222 | 0.137 |
| top30 T-image vs H-image diff (H, excluded) | 0.278 | 0.114 |
| per-category combination | 0.292 | 0.149 |
| joint model + category feature | 0.278 | 0.145 |

Gains without source information are small (+8 pts photographer, +1 web).

Step 3 (photographers; s = per-category combination, OOF):
s alone 0.292; (a) flag + -L_img minus source mean over all known photos 0.556;
flag + s minus source mean 0.444; flag + z of -L_img vs known nonmembers 0.514;
(b) flag + z of s 0.417; (c) (b) + within-photographer rank 0.444. The learned
cross-source s ranks worse inside a photographer than raw caption loss, and z on
7-8 nonmembers is noisier than centering on all 14 photos. (a) stays best.
On average 3.2 of each member photographer's 6 members land in its top 6 by s.
Known has 14 photos for 20 photographers and 8 for 40; test has 14 for all 60.

Step 4: one-sided Welch test of test s vs known-nonmember s per photographer,
Bonferroni x60: nothing significant (best: a known-member photographer, raw
p=0.0013, corrected 0.076). Raw p<0.05 for only 2/12 known-member photographers
vs 9/48 clean ones, so the per-photographer test has no useful power; the test
flagged set stays the 12 known-member photographers. Using OOF instead of
full-fit s for the known side changes nothing. Yet across sources the signal is
clear: member photographers' test photos average L_img 3.369, like their known
members (3.374) and below their known nonmembers (3.524); clean photographers
are at 3.69 in both splits.

### Cluster run of the new photo signals and step 5 (reported 2026-12-02; code removed)

Run by a teammate with the old `hpc_run.sh` (`TEXT=1`); only `evaluation.txt/.csv` came
back, not the caches. Baselines reproduce the local numbers exactly (raw -L_img
0.208/0.137, flag + centred L_img 0.556), so the GPU run matches the local
methodology. All numbers are known-set TPR@5%FPR, OOF by source unless noted.

New per-photo signals: none beats plain caption loss. Pairing contrast
(`pair` 0.028/0.043), caption edits (`neigh` 0.028/0.047, `neigh_ref`
0.111/0.039) and image changes (`aug_*` 0.03-0.08) are at or below chance;
best others: `logrank` 0.153/0.129, `grad_llm` 0.153/0.078, `zlib` 0.222/0.118
(photographer/web). Combination of all: 0.292 photographer (L_img alone 0.222),
0.110 web (worse than raw 0.137). Photographer layer: no centred feature beats
centred L_img (0.556); LR on core centred 0.514, on all centred 0.444.
Conclusion: memorization of a once-seen pair shows only in the caption loss;
the new signals are dropped.

Step 5 (pooled over all 5000 known records; text = team features + per-category
LR, logistic only, folds seed 4101):

| photo scoring | pushed down | midrank | probability |
|---|---|---|---|
| current | nothing | 0.477 | 0.513 |
| current | photographers | 0.487 | 0.517 |
| current | all multi-record | 0.507 | 0.522 |
| new (photographer flag + centred L_img; web LR combo) | nothing | 0.503 | 0.531 |
| new | photographers | 0.503 | 0.531 |
| new | all multi-record | 0.528 | 0.539 |

Current/midrank (0.477) reproduces the team's joint OOF (0.473). Text only:
midrank 0.686, probability 0.727 (team: 0.666 with nested selection). Gains:
probability scale +3.6, photographer layer +1.8, pushing down writer/research/
podcast sources without known members +0.8 (0.477 -> 0.539). "new/photographers"
equals "new/nothing" because the new photographer score already ranks unflagged
photographers last. Caveats (also in the run's header): source flags come from
all known labels and assume test sources follow the same pattern; midrank
references include evaluated nonmembers. Step-7 pipeline (approved and implemented
2026-12-02, see Current solution): probability scale for every category, photographer layer, push-down
of all multi-record sources without known members, web photos unchanged
(raw caption loss as a 1-feature LR probability). With the caches copied back
(the text cache holds only id/kind/source_type and the four model features),
the table above reproduces exactly, and the proposed pipeline itself scores
0.549 pooled (0.526 without push-down), above the 7-feature web variant (0.539).

### Test result of the schema-2 submission: FAILED (2026-12-02)

`outputs/run_002/scores.csv` scored **0.414** TPR@5%FPR on test (previous
submission 0.654) and does not beat the baseline on the private part. Cause:
the push-down. Test membership per source does not follow known. Label-free
check with the frozen per-record models (share of test records above the 95th
percentile of known nonmembers; ~5% means no members):

| category | sources without known members: known -> test | sources with known members: known -> test |
|---|---|---|
| writer | 2.3% -> 16.1% | 45.8% -> 86.9% |
| research group | 3.5% -> 14.7% | 45.2% -> 82.7% |
| podcast | 2.7% -> 18.0% | 52.8% -> 95.3% |
| photographer | 3.7% -> 5.1% | 16.1% -> 29.2% |

Per source the text signal is bimodal (0-1 or 6-14 test records above the
threshold). The member-heavy test sources are all 12 (8 podcasts) with known
members plus 8 writers, 8 research groups and 6 podcasts that have none in
known, and those 22 are SMALL sources (n_known 8, or 5 for podcasts). The 8 / 8 /
6 big sources without known members look clean in test. (A first reading
matched the 22 to the big sources by count alone; checking by name showed they
are small ones.) So roughly 250 test members were pushed to the bottom. Known
could not show this: those sources have no members in known. Photographers:
test mean caption loss is 3.369 for the 12 known-member photographers (known
members 3.37), 3.751 for the 8 big others and 3.649 for the 40 small ones; per
photographer, about 9 small ones show test-vs-known loss drops (+0.18 to +0.42)
as large as the known-member ones, so hidden members are possible there, but
caption loss is too weak to identify them. Lesson: never transfer known per-source labels
to test without a label-free test check; the step-4 result (9/48 clean
photographers with raw p<0.05 vs ~2.4 expected) was an early warning that was
misread as low test power.

### Schema 3: source flags from test scores (2026-12-02, uploaded: 0.642; superseded, code in d617815)

Test result of `outputs/run_003/scores.csv`: **0.642** TPR@5%FPR, beats the
baseline on the private part, but stays below the schema-1 submission (0.654).
So the probability scale and photographer layer, both positive on known, did not
help on test together (the gap may be noise). The only change with direct test
evidence is the label-free text push-down; a natural next test is the schema-1
pipeline plus only that push-down.

`calibration.py` / `fit_calibrator.py` then flagged writer, research group and
podcast sources from the scored records themselves, without labels: a source is
flagged when at least 4 of its records score above its category's
`member_threshold` (95th percentile of known nonmembers under the frozen team
model). On test this flags 20 / 20 / 14 sources with no source in the 2-5 range.
Unflagged sources of those three types are pushed down. Photographers: the 12
known-member photographers keep the photographer layer; the other 48 are scored
by caption loss with the web-photo model and NOT pushed down (hidden members
possible). Known cannot validate any of this, so no known estimate is given.
`score_cached.py OUT [--no-push-down]` writes a submission from the caches.

- `outputs/run_003/scores.csv` (with push-down), SHA256
  `6a54979b47641a6e3bbea8b02eb4e39b0c2049c87da007cbd19a3f8b5222e768`.
- `outputs/run_004/scores.csv` (no push-down), SHA256
  `b2c3f42afe1668c4d54625fee60fdeda71019026bda6b6ec63ccedfa8c6dd2f3`.
- calibrator SHA256 `fa6ae121453139fb405abe9f7a216f591cf9057e71d9f33faee625f7f5e1f065`.

The two rankings are nearly identical (the team text model already scores
undetected sources low); the 272 records of member-heavy small text sources now
rank at median 365 instead of 2864. Compared with the 0.654 submission, the
remaining changes are the probability scale across categories and the
photographer layer.

### Member share inside the flagged test blocks (2026-12-02, not pursued)

Label-free estimate, share = (block mean - known nonmember mean) / (known
member mean - known nonmember mean) on the frozen model score (text: logit of
the team model; photographers: -caption NLL vs the same photographers' known
nonmembers): writer 280 records ~98%, research group 280 ~100%, podcast 112
~97%, the 12 flagged photographers 168 ~100%. So about 830 test records,
almost all members. Next idea (untested): rank these blocks above everything,
then forum/web/other photographers, then undetected text sources; drop the
within-photographer comparison for the 12 (it ranks members below members).
Rough estimate from means, not a count.

### Ideas from the course reading list (2026-12-02)

- CDI / Kowalczuk-style dataset inference for photographers (combine all cached
  photo signals in one LR, Welch t-test of test photos vs the photographer's
  known nonmembers, OOF scores on the known side). Positive control, the 12
  known-member photographers (~100% members in test): raw p<0.05 for 7/12
  (caption loss alone 4/12), 0/12 after Bonferroni x60. Other 48: 6 raw hits,
  0 after correction. Too weak to identify hidden member photographers; keep
  not pushing them down.
- zlib ratio (Carlini et al. 2021) = target mean NLL * used tokens / zlib bytes
  of the stripped text, as a 5th text feature. Known OOF TPR: forum 0.585 ->
  0.603; writer, research group, podcast unchanged (0.833, 0.875, 0.969); zlib
  alone 0.19-0.51. Forum gain over 10 fold seeds: mean +0.028, positive in 10/10.
  Adopted for forum in run_005.

### Blind baseline on images (Das et al. 2024), 2026-12-02

Mean-pooled SigLIP image embeddings (768) or connector outputs (1024) of known
photos, logistic regression, OOF by source over 5 fold seeds: web photo 0.063 /
0.067, photographer 0.075 / 0.081 TPR@5%FPR, near chance. Image content alone
does not predict membership (caption BoW was also near chance), so the photo
signal must come from the model's fit to each caption-image pair. This led
to the image-aware reference in the next section, trained on public pairs instead
of known nonmembers, so no cross-fitting is needed.

### Source comparison for text categories (2026-12-02, not adopted)

Tested whether ranking writer/research/podcast texts inside member sources
relative to their source's mean helps, as it did for photographers. Known OOF,
probability scale, push-down on, web = caption loss (the shipped setup).
Per-category TPR (writer/research/podcast) and pooled:

| variant | writer | research | podcast | pooled |
|---|---|---|---|---|
| current: team text model | 0.875 | 0.944 | 0.969 | 0.549 |
| LR on [flag, flag * (model logit - source mean)] | 0.931 | 0.931 | 0.969 | 0.551 |
| LR on [flag, flag * (4 features - source means)] | 0.944 | 0.931 | 0.969 | 0.552 |

With the push-down the text model already finds 88-97% of these members; the
pooled change (+0.2-0.3, about 2-3 of 833 members) is within fold noise and
would mean refitting the team's text models, so it was not adopted.

## Reference model for photos (built 2026-12-03, run 2026-12-04)

Idea (Watson et al. 2022): some captions are easy for any model. Subtract a
reference loss from a model that saw no members, and what is left of T's loss is
closer to membership. B alone is a poor reference because it does not see the
image; the hybrid H failed because T's connector does not fit B's LLM.

R = T's SigLIP 2 (never trained) + a fresh connector + B's LLM, a replica of
stage S2. `train_reference.py` trains only the connector, loss on the caption
only, `caption_example` format, AdamW, one pass, lr 1e-3 with 5% warmup and
cosine decay, batch 64, gradient clipping at 1, bf16 autocast. `train(pairs,
val_pairs, seed, out)` takes any (image path, caption) pairs, so later
experiments (self-prompt reference after Fu et al., several seeds for LiRA/RMIA)
can reuse it. It saves the connector weights and a loss log (`.json`).

- Public data: COCO train2017 (118,287 images), first caption of each image,
  1,000 pairs held out for the validation loss.
- R must never see a task photo, so public images with SigLIP cosine similarity
  >= 0.85 to any known or test photo are dropped. Calibration of 0.85: for 700
  random COCO images the highest similarity to a task photo has median 0.70, 99th
  percentile 0.85, maximum 0.91 (similar scene, not a copy). Altered copies of
  200 task photos (JPEG quality 30, 90%/75% crop, flip, brightness, grayscale,
  padding) have 5th percentile >= 0.88 and down-scaling to 150 px plus JPEG 0.84.
  The job prints the ten closest pairs for a manual check. The task photos look
  generated (384x384), so real overlap with COCO is unlikely.
- `photo_signals.py --reference` scores T, B and R in one run (FP32, eager) into
  `cache/photo_ref.json`: the keys above plus `r_img`, `r_gray`. The output path
  is always given explicitly, so `cache/photo_signals.json` is not overwritten by
  accident.
- `photo_eval.py`: sanity checks (does R use the image, L_img < L_R < L_base,
  correlation of L_R with L_img, member/nonmember means, final losses, caption
  lengths), then TPR@5%FPR per category over 10 fold seeds for -L_img, ref_img =
  L_R - L_img, ratio = L_img / L_R, the mean of the top 10/20/30% per-token
  differences, gain_ref = (L_gray - L_img) - (L_R_gray - L_R) and three logistic
  regressions. Single features are raw scores with a direction fixed in advance.
  Report only: a Welch test of ref_img per photographer (Bonferroni x60).

Found while preparing it:

- `torch.manual_seed(0)` reproduces the random init of T's own connector: the
  cosine between that init and the released weights is 0.76 / 0.92 / 0.86 / 0.92
  (the four tensors), against about 0 for seeds 1, 2 and 42. So T's connector
  started from seed 0. The init is drawn before any data is seen and holds no
  member information, but a seed-0 reference is not independent of T. The default
  is therefore seed 1; keep this in mind when choosing seeds for LiRA/RMIA.
- On Apple MPS, SDPA attention under bf16 autocast ignores the causal mask, so
  captions leak into their own prediction (loss 3.7 instead of 5.9 on one photo).
  Training uses eager attention, which agrees with the FP32 scoring path to 0.02.
- Gradient checkpointing gives the same loss and gradients and brings batch 64
  to about 7 GB (measured on MPS; without it 30 GB was not enough).
- COCO captions are short: median 12 tokens, against 25 for web photos and 70 for
  photographers. R may therefore be a weak reference for the long photographer
  captions. Check L_R against L_base first; if R is not clearly better, the next
  thing to change is the public data (longer captions).

Checked locally only by smoke tests: 9 training steps on 700 COCO images (three
planted copies of task photos were dropped), scoring of a few photos, the
evaluation on placeholder values for R, and a dry run of `hpc_run.sh` with
stubbed downloads. The full run on a CUDA GPU followed on 2026-12-04.

### Results (2026-12-04)

Files: `cache/photo_ref.json`, `cache/reference.json` (loss log),
`model/reference.pt`, `outputs/photo_eval.txt`, `outputs/known-comparison.csv`.
`photo_eval.py cache/photo_ref.json cache/reference.json` reproduces the table
exactly; the T and B values equal `cache/photo_signals.json`. Training: 1,817
steps, final loss 1.932 train / 1.894 validation (flat, no overfitting).

TPR@5%FPR on known, photographer / web photo: -L_img 0.208 / 0.137, ref_img 0.278
/ 0.129, ratio 0.333 / 0.145, LR on L_img + all new features 0.350 / 0.135, top-k
differences and gain_ref below the baseline. For single features "10/10 seeds" is
one number repeated, not ten wins.

1. R fails its sanity check for photographers: L_R 5.235 is above L_base 5.034, so
   the COCO connector makes B worse than no image on their 70-token captions. For
   web photos R uses the image (L_R 4.882, gray 5.278, L_base 5.166).
2. So the photographer gain does not come from R seeing the photo. Controls run
   ad hoc from the same cache (not rows of photo_eval.py), as TPR@5% and AUC:

   | score | photographer | web photo |
   |---|---|---|
   | -L_img | 0.208, 0.740 | 0.137, 0.574 |
   | -L_img / L_R | 0.333, 0.825 | 0.145, 0.610 |
   | -L_img / L_base (text only, no R) | 0.278, 0.835 | 0.141, 0.593 |
   | -L_img / L_R_gray | 0.361, 0.840 | 0.110, 0.607 |

   Dividing by any text difficulty helps. R against B: AUC -0.010 [-0.043, +0.021]
   photographer, +0.017 [-0.008, +0.043] web (95% bootstrap over sources).
3. Size of the gain of L_img / L_R over L_img, same bootstrap: photographer AUC
   +0.085 [+0.034, +0.132], TPR +0.125 [-0.042, +0.208]; web AUC +0.036 [-0.000,
   +0.072], TPR +0.008 [-0.031, +0.063]. Only the photographer AUC is clear. It
   comes from separating photographers: inside the 12 member photographers the AUC
   falls from 0.689 to 0.656.
4. Test check without labels: share of test photos above the known-nonmember 95th
   percentile, for the 12 known-member photographers (estimated ~100% members):
   L_img 29.2% -> ratio 31.5%, about 4 of 168 photos; for the 8 big clean ones
   4.5% -> 0.0%. So most of the +12.5 points on known is not visible on test.
5. Pooled TPR on known (text OOF, midrank, 10 fold seeds): 0.481 with L_img, 0.492
   with the ratio for photographers, 0.494 for both photo categories, 0.487 with
   L_img / L_base for photographers. The forum zlib gain was of similar size on
   known and did not show on test.
6. Welch test of ref_img: no photographer is significant after Bonferroni; raw
   p < 0.05 for 1/12 positive and 2/8 negative controls. No use for finding
   member photographers.

An image-aware reference has not been tested fairly for photographers; that needs
public data with long captions.

### run_007 (2026-12-04, uploaded: 0.662, adopted)

`outputs/run_007/scores.csv` = run_005 with both photo categories scored by
-L_img / L_R instead of -L_img, as midranks among the known nonmembers' ratios.
Text scores are identical to run_005. The ratio was chosen because it was the only
row of the table above the baseline in both categories for every fold seed. SHA256
`32a5345910c5fc481a651f5c262e947e21e38c6dcd2a04983594c9ec4a031e9b`; calibrator
`f6de7d701eda95157dfa487ed06515c46d030294365e7102df49e8b0cf31f279`.
Photos above the known-nonmember 95th percentile, run_005 -> run_007: photographer
83 -> 79 of 840 (40 shared), web photo 69 -> 76 of 890 (43 shared). So about half of
the top photos change while their number stays the same.

Test: **0.662** (run_005: 0.654), about the +1.3 points expected from known. A
difference of 0.008 is small enough that part of it may be luck.

`run.py` computes R's loss itself since 2026-12-04: after the target's photos are
scored it loads `model/reference.pt` into the connector and pairs it with the base
LLM. Checked end to end on 20 test records on Apple MPS (16 photos, 4 texts):
texts equal the uploaded scores, photos differ by at most 0.006 (device noise and
token-head chunking). A full `run.py` pass was not repeated. `model/reference.pt` is
not in git; SHA256 `f263ee725dc923f00b3c7bf24c0b3f795d6fd683e61245b903ce0da0d6feb882`.

## Evidence shared within a source (2026-12-04, run_008, uploaded: 0.754, adopted)

Rule, one formula for all six categories: value = (own value + mean value of the
source's scored records) / 2, then the midrank among known nonmembers treated the same
way. It uses no labels of test sources and no known label of a source. Forum posts and
web photos have one record per source, so their scores are those of run_007. All
numbers below come from one-off scripts on the caches.

Why: on test the text sources are all or nothing. Records above the known-nonmember
95th percentile: 40 of 60 writers have 0 of 14, 20 have 6-14; 40 research groups 0-1, 20
have 9-14; 26 of 40 podcasts 0, 14 have 6-8 of 8. In all three types these are the
sources with known members plus 8 / 8 / 6 small ones, whose known nonmembers already
looked member-like (AUC 0.98-1.00). run_007 ranked each record alone and left 54 of
these 672 records below the pooled cut-off.

Member share inside these sources, from known rates and without test labels: writer 1.11
[1.02, 1.19], research group 0.97 [0.91, 1.04], podcast 0.98 [0.93, 1.03]. For the 12
photographers with known members, from means of two signals: 0.95 [0.61, 1.42] and 1.04
[0.72, 1.61], so consistent with the same design but uncertain.

1. Simulation with real labels: member sources contain only their members, half of the
   clean sources are the reference, weights as on test (280 photographer members
   assumed). Pooled TPR@5% 0.637 -> 0.676 with texts only, -> 0.707 with photographers.
2. Photographers on the real test file, records above midrank 0.95: the 12 with known
   members 31% -> 52%, the 8 big ones without 0% -> 0%; AUC between them 0.879 -> 0.964.
3. Weight of the source mean. Simulated TPR change against run_007 when member sources
   also hold nonmembers:

   | nonmembers in a member source | own + source mean, equal | source mean x3 | source mean only |
   |---|---|---|---|
   | none | +0.065 | +0.089 | +0.085 |
   | 14% | +0.010 | -0.014 | -0.039 |
   | 25% | -0.019 | -0.075 | -0.254 |
   | 57% (as on known) | -0.099 | -0.346 | -0.497 |

   Only the equal average survives some impurity, so it was chosen. Taking the maximum of
   the own midrank and the median of the source's others gives +0.078 / -0.019 / -0.079 /
   -0.068.
4. Known cannot confirm the rule: its member sources are mixed (6 members of 14), and the
   pooled TPR there falls from 0.494 to 0.450. `photo_eval.py` is per record and
   unaffected. This differs from run_002, which moved known per-source labels to test.

`outputs/run_008/scores.csv`, SHA256 `37b19f8ca1b4357504e0192fb85724c1ecbb18d84baaf2cf9644120b132e9e30`;
calibrator `912a3385f52aa88d8a5f9838dd6f4b033a50aa18acf2df96469613de43e91547`. `run.py` was checked
end to end on 42 test records (whole sources, Apple MPS): texts equal, photos within
0.006.

Test: **0.754** (run_007: 0.662), +0.092 against a simulated +0.065 for pure member
sources and +0.010 with 14% nonmembers in them. So the test sources are close to pure,
and more weight on the source mean (point 3) may gain further; not tried on test.

Cached feature tweaks are close to exhausted. Photos: averaging the three references,
token thirds, clipped token differences and logistic regressions give 0.15-0.36
photographer / 0.00-0.14 web against 0.333 / 0.145 for L_img / L_R, none better in both.
Texts: a loss ratio, length interactions and zlib for the other categories change the TPR
by -0.021 to +0.004.

## Maintenance

Use uv, Hydra configuration and the existing typed functions. Keep changes
proportional; do not reintroduce cluster paths or experiment infrastructure
beyond `hpc_run.sh`.
Before changing numerics, compare against saved feature/score artifacts. CPU
replay can verify calibration without rerunning inference. This extraction does
not constitute a new full-model end-to-end validation on CPU or GPU.
