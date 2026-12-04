"""Refit the forum-post model and the nonmember scores of every category in calibrator.json.

Usage: python fit_calibrator.py
The other text models are those of the first 0.654 submission, unchanged.
Forum: refit like the team's text models, StandardScaler + logistic regression (C=1, lbfgs, max_iter=2000) on all known
forum posts, with the zlib ratio as a 5th feature.
`nonmember_scores` are calibration.evidence of the known nonmembers, the same value that is computed for a scored record.
Known OOF TPR for forum: 0.585 -> 0.603, positive over 10 fold seeds (see AGENTS.md).
Needs data/known.jsonl, cache/photo_ref.json and cache/text_features.json.
"""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from calibration import evidence
from features import zlib_ratio

FORUM_FEATURES = ["ref", "minkpp_70", "log1p_used_tokens", "base_mean_nll", "zlib_ratio"]


def cached_features(rows):
    """Feature records as features.py writes them, rebuilt from the caches (texts get their zlib ratio)."""
    photos = [
        dict(id=c["id"], nll=-float(np.mean(c["img"])), reference_nll=-float(np.mean(c["r_img"])))
        for c in json.load(open("cache/photo_ref.json"))
    ]
    out = []
    for f in json.load(open("cache/text_features.json")) + photos:
        if f["id"] not in rows:
            continue
        r = rows[f["id"]] | f | {"kind": rows[f["id"]]["kind"]}
        if r["kind"] == "text":  # cache has ref = base - target and log1p(used tokens)
            used = round(np.expm1(r["log1p_used_tokens"]))
            r["zlib_ratio"] = zlib_ratio(r["text"], r["base_mean_nll"] - r["ref"], used)
        out.append(r)
    return out


if __name__ == "__main__":
    known = {r["id"]: r for r in map(json.loads, open("data/known.jsonl"))}
    features = cached_features(known)
    forum = [r for r in features if r["source_type"] == "forum post"]
    X, y = np.array([[r[f] for f in FORUM_FEATURES] for r in forum]), np.array([r["member"] for r in forum])
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(X), y)

    bundle = json.load(open("calibrator.json"))
    bundle["text"]["groups"]["forum post"] = dict(
        method="calibrated + zlib_ratio",
        features=FORUM_FEATURES,
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coefficient=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
        fitted_records=len(y),
        fitted_members=int(y.sum()),
    )
    for category, group in (bundle["text"]["groups"] | bundle["photo"]["groups"]).items():
        nonmembers = [r for r in features if r["source_type"] == category and not r["member"]]
        group["nonmember_scores"] = np.sort(evidence(nonmembers, group, bundle["text"]["features"])).tolist()
    json.dump(bundle, open("calibrator.json", "w"), indent=2)
    print(f"refit forum model on {len(y)} known posts ({int(y.sum())} members) and all nonmember scores")
