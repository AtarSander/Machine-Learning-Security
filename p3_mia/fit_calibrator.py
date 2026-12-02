"""Refit calibrator.json for the pooled probability scale (step 7 of the photo work).

Keeps the team's text models unchanged, fits the two photo models on all known photos, and stores which
multi-record sources have members in known. Needs data/known.jsonl, cache/photo_signals.json and
cache/text_features.json. The caption loss of a photo is the mean of its cached per-token losses under
T given the image, i.e. the `nll` that features.photo_features computes.
"""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from calibration import calibrated, photographer_inputs
from photo_eval import tpr_at

PUSH_DOWN = ["photographer", "writer", "research group", "podcast"]  # sources shared by known and test


def fit(X, y):
    """Standardised logistic regression (C=1, lbfgs, max_iter=2000, as for the team's text models)."""
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(X), y)
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), coefficient=model.coef_[0].tolist(),
                intercept=float(model.intercept_[0]), fitted_records=len(y), fitted_members=int(sum(y)))


def cached_features(rows):
    """Feature records as features.py writes them, rebuilt from the caches."""
    photos = [dict(id=c["id"], nll=-float(np.mean(c["img"]))) for c in json.load(open("cache/photo_signals.json"))]
    texts = json.load(open("cache/text_features.json"))
    return [rows[f["id"]] | f | {"kind": rows[f["id"]]["kind"]} for f in texts + photos if f["id"] in rows]


if __name__ == "__main__":
    known = {r["id"]: r for r in map(json.loads, open("data/known.jsonl"))}
    features = cached_features(known)
    members = sorted({r["source"] for r in known.values() if r["member"] and r["source_type"] in PUSH_DOWN})

    bundle = json.load(open("calibrator.json"))
    for group in bundle["text"]["groups"].values():
        group.pop("nonmember_scores", None)
    bundle["text"]["output"] = "P(member) from the frozen logistic model; combined in calibration.py."
    web = [r for r in features if r["source_type"] == "web photo"]
    pg = [r for r in features if r["source_type"] == "photographer"]
    bundle["photo"] = {
        "method": "web photo: LR on -caption NLL; photographer: LR on [flag, flag * (-NLL minus photographer mean)]",
        "max_len": 256,
        "groups": {
            "photographer": fit(photographer_inputs(pg, set(members)), [r["member"] for r in pg]),
            "web photo": fit([[-r["nll"]] for r in web], [r["member"] for r in web]),
        },
    }
    bundle["member_sources"] = members
    bundle["push_down_source_types"] = PUSH_DOWN
    bundle["schema_version"] = 2
    bundle["calibration"] = ("Per-category logistic P(member) on one scale; multi-record sources without known "
                             "members pushed below the rest (p/2 vs 0.5 + p/2). Not probabilities after push-down.")
    bundle["validation_reference"] = ("Known source-OOF pooled TPR 0.549 at FPR<=5% (exploratory: source flags "
                                      "from known labels; current solution 0.477 under the same evaluation).")

    scores = {s["id"]: s["score"] for s in calibrated(features, bundle)}
    resubstitution = tpr_at([scores[r["id"]] for r in features], [r["member"] for r in features])
    print(f"known resubstitution pooled TPR@5%FPR: {resubstitution:.3f} (OOF estimate 0.549)")
    assert resubstitution >= 0.54, "refit calibrator does not reproduce the evaluated pipeline"
    json.dump(bundle, open("calibrator.json", "w"), indent=2)
    print(f"wrote calibrator.json: {len(members)} member sources, photo groups refit")
