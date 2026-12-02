"""Refit the forum-post model in calibrator.json with the zlib ratio as a 5th feature.

Usage: python fit_calibrator.py [--flag-photographers]
Everything else is the calibrator of the 0.654 submission, unchanged (this is run_005, also 0.654 on test).
--flag-photographers additionally ranks the photos of the 12 photographers with members in known above all
other records (run_006, not scored): label-free test checks put those photos at ~92-100% members.
The forum model is refit like the team's text models: StandardScaler + logistic regression (C=1, lbfgs, max_iter=2000) on all known forum
posts, and `nonmember_scores` are its probabilities on the known forum nonmembers (per-category midrank).
Known OOF TPR for forum: 0.585 -> 0.603, positive over 10 fold seeds (see AGENTS.md).
Needs data/known.jsonl, cache/photo_signals.json and cache/text_features.json.
"""

import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from features import zlib_ratio

FORUM_FEATURES = ["ref", "minkpp_70", "log1p_used_tokens", "base_mean_nll", "zlib_ratio"]


def cached_features(rows):
    """Feature records as features.py writes them, rebuilt from the caches (texts get their zlib ratio)."""
    photos = [dict(id=c["id"], nll=-float(np.mean(c["img"]))) for c in json.load(open("cache/photo_signals.json"))]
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
    forum = [r for r in cached_features(known) if r["source_type"] == "forum post"]
    X, y = np.array([[r[f] for f in FORUM_FEATURES] for r in forum]), np.array([r["member"] for r in forum])
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(X), y)
    prob = model.predict_proba(scaler.transform(X))[:, 1]

    bundle = json.load(open("calibrator.json"))
    bundle["text"]["groups"]["forum post"] = dict(
        method="calibrated + zlib_ratio",
        features=FORUM_FEATURES,
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coefficient=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
        nonmember_scores=np.sort(prob[y == 0]).tolist(),
        fitted_records=len(y),
        fitted_members=int(y.sum()),
    )
    bundle["photo"]["groups"]["photographer"].pop("flagged_sources", None)
    if "--flag-photographers" in sys.argv:
        photographers = sorted({r["source"] for r in known.values() if r["member"] and r["source_type"] == "photographer"})
        assert len(photographers) == 12
        bundle["photo"]["groups"]["photographer"]["flagged_sources"] = photographers
    json.dump(bundle, open("calibrator.json", "w"), indent=2)
    print(f"refit forum model on {len(y)} known posts ({int(y.sum())} members); other groups unchanged")
