"""Evaluate the reference model R as difficulty calibration for photos (Watson et al. 2022), on the known set.

Reads cache/photo_ref.json (photo_signals.py --reference) and results/reference.json (train_reference.py).
Metric (team definition): TPR at FPR <= 5%, where a threshold always takes whole groups of tied scores.
Per record, no source information. Logistic regressions are out-of-fold, 5 folds grouped by source.

python photo_eval.py [CACHE TRAINING_LOG]
"""

import json
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr, ttest_ind
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CATEGORIES = ["photographer", "web photo"]
FOLD_SEEDS = range(4101, 4111)  # 4101 is the team's
NEW = ["ref_img", "ratio", "top10", "top20", "top30", "gain_ref"]
LOW_MEANS_MEMBER = ["L_img", "ratio"]
TABLE = {"-L_img (baseline)": ["L_img"]} | {f: [f] for f in NEW} | {
    "LR: L_img, L_R": ["L_img", "L_R"],
    "LR: L_img, L_R, L_base, log_len": ["L_img", "L_R", "L_base", "log_len"],
    "LR: L_img, all new": ["L_img"] + NEW,
}


def tpr_at(scores, labels, fpr=0.05):
    """Best TPR whose false positives stay within fpr * negatives; thresholds only between tie groups."""
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    s, y = np.asarray(scores, float)[order], np.asarray(labels)[order]
    end_of_tie_group = np.r_[s[1:] != s[:-1], True]
    tp, fp = np.cumsum(y)[end_of_tie_group], np.cumsum(1 - y)[end_of_tie_group]
    allowed = fp <= fpr * (1 - y).sum()
    return tp[allowed].max(initial=0) / y.sum()


def column(recs, feature):
    return np.array([r[feature] for r in recs])


def oof_prob(recs, feats, seed, folds=5):
    """Out-of-fold P(member) from a standardised logistic regression, folds grouped by source."""
    X, y = np.column_stack([column(recs, f) for f in feats]), column(recs, "member")
    prob = np.zeros(len(recs))
    for train, test in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, column(recs, "source")):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[train], y[train])
        prob[test] = model.predict_proba(X[test])[:, 1]
    return prob


def features(c):
    """Scalar features of one cached photo. L_* are mean caption losses: T with the photo / a gray image, B alone, R."""
    logp = {k: np.array(c[k]) for k in ["img", "gray", "base", "r_img", "r_gray"]}
    f = {"L_img": "img", "L_gray": "gray", "L_base": "base", "L_R": "r_img", "L_R_gray": "r_gray"}
    f = {name: -logp[k].mean() for name, k in f.items()}
    f["log_len"] = np.log(len(logp["img"]))
    f["ref_img"] = f["L_R"] - f["L_img"]  # Watson et al. 2022
    f["ratio"] = f["L_img"] / f["L_R"]  # in the style of Carlini et al. 2021
    f["gain_ref"] = (f["L_gray"] - f["L_img"]) - (f["L_R_gray"] - f["L_R"])  # how much more T gains from the photo than R
    diff = np.sort(logp["img"] - logp["r_img"])[::-1]
    for k in [10, 20, 30]:  # mean of the top k% per-token differences
        f[f"top{k}"] = diff[: max(1, len(diff) * k // 100)].mean()
    return f


def load(cache):
    """All photos (known + test) as task rows merged with their features."""
    rows = {r["id"]: r | {"split": s} for s in ["known", "test"] for r in map(json.loads, open(f"data/{s}.jsonl"))}
    return [rows[c["id"]] | features(c) for c in json.load(open(cache))]


def report_sanity(known, log):
    print("Sanity checks on known\n\nMean caption loss (R uses the image: L_R clearly below L_R_gray and L_base)")
    print(f"{'':14s}L_img   L_R     L_R_gray  L_base  R uses image  L_img < L_R < L_base")
    for c, g in known.items():
        img, r, r_gray, base = [column(g, f).mean() for f in ["L_img", "L_R", "L_R_gray", "L_base"]]
        print(f"{c:14s}{img:.3f}   {r:.3f}   {r_gray:.3f}     {base:.3f}   {r < min(r_gray, base)!s:13s}{img < r < base}")

    print("\nCorrelation of L_R with L_img on nonmembers")
    for c, g in known.items():
        nonmembers = [r for r in g if not r["member"]]
        x, y = column(nonmembers, "L_R"), column(nonmembers, "L_img")
        print(f"{c:14s}Pearson {pearsonr(x, y).statistic:.3f}   Spearman {spearmanr(x, y).statistic:.3f}")

    print("\nMember / nonmember means (R has no members, so L_R should not separate them)")
    for c, g in known.items():
        y = column(g, "member") == 1
        means = [f"{f} {column(g, f)[y].mean():.3f} / {column(g, f)[~y].mean():.3f}" for f in ["L_R", "ref_img"]]
        print(f"{c:14s}" + "   ".join(means))

    train_loss, val_loss = np.mean(log["train"][-200:]), log["val"][-1][1]
    print(f"\nFinal loss of R on public pairs: train {train_loss:.3f} (last 200 steps), validation {val_loss:.3f}")
    print("\nCaption tokens incl. EOT, percentiles 5 / 25 / 50 / 75 / 95")
    lengths = {"public": log["caption_tokens"]} | {c: np.exp(column(g, "log_len")) for c, g in known.items()}
    for name, n in lengths.items():
        print(f"{name:14s}" + " / ".join(f"{q:.0f}" for q in np.percentile(n, [5, 25, 50, 75, 95])))


def report_tpr(known):
    print(f"\n\nTPR@5%FPR on known: mean over {len(FOLD_SEEDS)} fold seeds, and seeds where the row beats -L_img")
    print("Single features are raw scores with the direction fixed in advance, so they are the same for every seed.")
    print(f"{'':34s}" + "".join(f"{c:16s}" for c in CATEGORIES))
    for name, feats in TABLE.items():
        cells = ""
        for g in known.values():
            y, baseline = column(g, "member"), tpr_at(-column(g, "L_img"), column(g, "member"))
            if len(feats) == 1:
                sign = -1 if feats[0] in LOW_MEANS_MEMBER else 1
                tprs = [tpr_at(sign * column(g, feats[0]), y)] * len(FOLD_SEEDS)
            else:
                tprs = [tpr_at(oof_prob(g, feats, seed), y) for seed in FOLD_SEEDS]
            cells += f"{np.mean(tprs):.3f}  {sum(t > baseline for t in tprs):2d}/{len(tprs)}    "
        print(f"{name:34s}{cells}")


def report_photographers(recs):
    """One-sided Welch test per photographer: is ref_img higher on the test photos than on the known nonmembers?"""
    positive, negative = "with known members (positive control)", "big, without known members (negative control)"
    groups = {positive: [], negative: [], "others (8 known photos)": []}
    sources = sorted({r["source"] for r in recs if r["source_type"] == "photographer"})
    for source in sources:
        mine = [r for r in recs if r["source"] == source]
        test = column([r for r in mine if r["split"] == "test"], "ref_img")
        clean = column([r for r in mine if r.get("member") == 0], "ref_img")
        p = ttest_ind(test, clean, equal_var=False, alternative="greater").pvalue
        group = positive if any(r.get("member") for r in mine) else negative if len(clean) == 14 else "others (8 known photos)"
        groups[group].append((p, min(1, p * len(sources)), test.mean() - clean.mean(), source))
    print("\n\nPhotographers: Welch test of ref_img, test photos > known nonmembers (report only, not used in any score)")
    for name, rows in groups.items():
        raw, corrected = [sum(row[i] < 0.05 for row in rows) for i in (0, 1)]
        print(f"\n{len(rows)} {name}: p < 0.05 for {raw}, after Bonferroni for {corrected}")
        print("  p       Bonferroni  mean difference")
        for p, corrected, diff, source in sorted(rows):
            print(f"  {p:.4f}  {corrected:.4f}      {diff:+.3f}           {source}")


if __name__ == "__main__":
    cache, log = sys.argv[1:] or ["cache/photo_ref.json", "results/reference.json"]
    recs = load(cache)
    known = {c: [r for r in recs if r["split"] == "known" and r["source_type"] == c] for c in CATEGORIES}
    report_sanity(known, json.load(open(log)))
    report_tpr(known)
    report_photographers(recs)
