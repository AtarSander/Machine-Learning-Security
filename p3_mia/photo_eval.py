"""Evaluate the photo signals from photo_signals.py on the known set.

Metric (team definition): TPR at FPR <= 5%, where a threshold always takes whole groups of tied scores.
All model scores are out-of-fold, with folds grouped by source (team protocol: 5 folds, seed 4101).
"""

import json
import zlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CACHE = "cache/photo_signals.json"
CATEGORIES = ["photographer", "web photo"]
NOT_FEATURES = {"id", "kind", "source_type", "source", "title", "caption", "image", "member", "split"}


def tpr_at(scores, labels, fpr=0.05):
    """Best TPR whose false positives stay within fpr * negatives; thresholds only between tie groups."""
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    s, y = np.asarray(scores, float)[order], np.asarray(labels)[order]
    end_of_tie_group = np.r_[s[1:] != s[:-1], True]
    tp, fp = np.cumsum(y)[end_of_tie_group], np.cumsum(1 - y)[end_of_tie_group]
    allowed = fp <= fpr * (1 - y).sum()
    return tp[allowed].max(initial=0) / y.sum()


def oof_prob(recs, X, folds=5, seed=4101):
    """Out-of-fold P(member) from a standardised logistic regression, folds grouped by source."""
    y, groups = np.array([r["member"] for r in recs]), [r["source"] for r in recs]
    prob = np.zeros(len(recs))
    for train, test in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[train], y[train])
        prob[test] = model.predict_proba(X[test])[:, 1]
    return prob


def matrix(recs, feats):
    return np.array([[r[f] for f in feats] for r in recs])


def top_k_mean(values, k):
    """Mean of the largest k-fraction of values (at least one)."""
    return np.sort(values)[::-1][: max(1, int(k * len(values)))].mean()


def features(c, row):
    """Scalar features of one cached photo. L_* are mean caption losses; deltas are 'changed minus own'."""
    logp = {k: np.array(c[k]) for k in ["img", "gray", "noimg", "base"]}
    L = {k: -v.mean() for k, v in logp.items()}
    f = {
        "L_img": L["img"], "L_gray": L["gray"], "L_noimg": L["noimg"], "L_base": L["base"],
        "gain_gray": L["gray"] - L["img"],  # how much the real image helps vs a gray one
        "gain_noimg": L["noimg"] - L["img"],  # ... vs no image at all
        "pair": np.mean(c["other"]) - L["img"],  # own image vs other images
        "neigh": np.mean(c["neigh_t"]) - L["img"],  # loss rise on edited captions
        "neigh_ref": np.mean(c["neigh_t"]) - L["img"] - (np.mean(c["neigh_b"]) - L["base"]),  # ... minus the same rise under B
        "top1": np.mean(np.array(c["rank"]) == 0),
        "logrank": np.mean(np.log1p(c["rank"])),
        "late": -logp["img"][len(logp["img"]) // 2:].mean(),  # loss on the second half of the caption
        "zlib": L["img"] * len(logp["img"]) / len(zlib.compress(row["caption"].encode())),
        "log_len": np.log(len(logp["img"])),
        "image_norm": c["image_norm"],
    }
    f |= {f"aug_{k}": v - L["img"] for k, v in c["aug"].items()}
    f |= {f"grad_{k}": np.log(v) for k, v in c["grad"].items()}
    for k in [0.1, 0.2, 0.3]:  # B cannot score the first caption token, so T's list is shifted by one
        f[f"top{int(k * 100)}_noimg_vs_base"] = top_k_mean(logp["noimg"][1:] - logp["base"], k)
    return f


def load(cache=CACHE):
    """All photos (known + test) as task rows merged with their features."""
    rows = {r["id"]: r | {"split": s} for s in ["known", "test"] for r in map(json.loads, open(f"data/{s}.jsonl"))}
    return [rows[c["id"]] | features(c, rows[c["id"]]) for c in json.load(open(cache))]


def centred_by_photographer(recs, feats):
    """Each feature minus the mean over the same photographer's photos in the same split."""
    X = matrix(recs, feats)
    key = [(r["source"], r["split"]) for r in recs]
    means = {k: X[[q == k for q in key]].mean(0) for k in set(key)}
    return X - np.array([means[k] for k in key])


def flagged_prob(recs, flagged, X, folds=4):
    """P(member) for photos of flagged photographers, out-of-fold by photographer; others are placed below them."""
    y, groups = np.array([r["member"] for r in recs]), np.array([r["source"] for r in recs])
    score = -1.0 - matrix(recs, ["L_img"])[:, 0] / 100  # below every probability, ordered by caption loss
    idx = np.flatnonzero(flagged)
    for train, test in StratifiedGroupKFold(folds, shuffle=True, random_state=4101).split(idx, y[idx], groups[idx]):
        model = LogisticRegression().fit(X[idx[train]], y[idx[train]])
        score[idx[test]] = model.predict_proba(X[idx[test]])[:, 1]
    return score


def report_per_record(known, feats):
    """Per-record models without source information."""
    print(f"\nPer-record, TPR@5%FPR\n{'feature':24s} photographer  web photo")
    by_cat = {c: [r for r in known if r["source_type"] == c] for c in CATEGORIES}
    rows = {"current: -L_img (raw)": {c: tpr_at(-matrix(g, ["L_img"])[:, 0], [r["member"] for r in g]) for c, g in by_cat.items()}}
    for name, fs in [(f, [f]) for f in feats] + [("combination (all)", feats)]:
        rows[name] = {c: tpr_at(oof_prob(g, matrix(g, fs)), [r["member"] for r in g]) for c, g in by_cat.items()}
    for name, v in rows.items():
        print(f"{name:24s} {v['photographer']:.3f}        {v['web photo']:.3f}")


def report_photographer_layer(known, feats):
    """Flag photographers with members in known, then rank inside them by photographer-centred features."""
    pg = [r for r in known if r["source_type"] == "photographer"]
    y = np.array([r["member"] for r in pg])
    flagged = np.array([r["source"] in {q["source"] for q in pg if q["member"]} for r in pg])
    Xc = StandardScaler().fit_transform(centred_by_photographer(pg, feats))
    # Single features: direction taken from the labels, so these rows are optimistic and only rank ideas.
    single = {}
    for i, f in enumerate(feats):
        sign = np.sign(np.corrcoef(Xc[flagged, i], y[flagged])[0, 1])
        single[f"flag + centred {f}"] = tpr_at(flagged * 100 + sign * Xc[:, i], y)
    results = dict(sorted(single.items(), key=lambda kv: -kv[1])[:8])
    results["(a) flag + centred -L_img (current best)"] = tpr_at(flagged * 100 - Xc[:, feats.index("L_img")], y)
    core = [feats.index(f) for f in ["L_img", "pair", "neigh_ref", "grad_connector", "gain_gray"]]
    results["flag + LR on core centred (OOF)"] = tpr_at(flagged_prob(pg, flagged, Xc[:, core]), y)
    results["flag + LR on all centred (OOF)"] = tpr_at(flagged_prob(pg, flagged, Xc), y)
    print("\nPhotographer source layer, TPR@5%FPR")
    for name, v in results.items():
        print(f"  {name:48s} {v:.3f}")


if __name__ == "__main__":
    recs = load()
    known = [r for r in recs if r["split"] == "known"]
    feats = [k for k in recs[0] if k not in NOT_FEATURES]
    report_per_record(known, feats)
    report_photographer_layer(known, feats)
