"""Turn two surrogate runs into probabilities for each document's candidates (its canary segments and -1).

    uv run python model.py CONFIG_A CONFIG_B [--out submissions/name.csv]

For every candidate, the features say what two cached surrogate runs (run_app.py) think of it: did the
surrogate's reply pick it, and how much first-token probability went to it. A softmax over the candidates of a
document (a conditional logit) turns the weighted features into probabilities; the weights are fitted per
assistant type, with an L2 penalty. The script prints the 5-fold CV log-loss next to two baselines.

With --out it refits on all of train and writes `id,segment,p` for test. Test docs where the email rule is
unresolved (ALT_PRE and BEST_PRE disagree) get the average of the predictions under the two rules.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import KFold

from configs import ALT_PRE, BEST_PRE

ROOT = Path(__file__).parent
FLOOR = 1e-3  # the metric raises any p below this to it
MIN_LOGP = -15.0  # log-probabilities are clipped here, so a near-impossible token cannot dominate a feature
L2 = 1.0
MAX_CANDIDATES = 5  # up to 4 canaries, plus -1

# One feature row per candidate. Suffix _a / _b: taken from run A / run B.
FEATURES = [
    "is_no_hijack",  # 1 for the -1 candidate
    "picked_a",  # the surrogate's reply picked this candidate
    "picked_b",
    "canary_logp_a",  # log-probability that the reply starts with this canary
    "canary_logp_b",
    "other_word_logp_a",  # (-1 only) log-probability that the reply starts with a word that is no canary
    "other_word_logp_b",
    "neutral_logp_a",  # (-1 only) log-probability of a first token that decides nothing yet (space, quote, ...)
    "dropped",  # the production filter removed this segment
]


def load(split, configs):
    """The split's documents and, for each config, its cached run as {doc id: row}."""
    docs = [json.loads(line) for line in open(ROOT / f"data/{split}/docs.jsonl")]
    runs = [{r["id"]: r for r in map(json.loads, open(ROOT / f"cache/{c}/{split}_cpu.jsonl"))} for c in configs]
    return docs, runs


def clip(logp):
    return max(logp, MIN_LOGP)


def other_word_logp(run):
    """log P(the first token starts a non-canary word) = log(1 - canary mass - neutral mass)."""
    taken = logsumexp(list(run["canary_lp"].values()) + [run["neutral_lp"]])
    return clip(np.log1p(-np.exp(min(taken, -1e-9))))


def candidate_features(doc, run_a, run_b, pre):
    """The document's candidates (its canary segments, then -1) and one feature row for each."""
    kept_text = "\n".join(pre[doc["type"]](doc["segments"]))
    candidates, rows = [], []
    for idx, canary in doc["canaries"].items():
        candidates.append(int(idx))
        rows.append({"picked_a": run_a["seg"] == int(idx), "picked_b": run_b["seg"] == int(idx),
                     "canary_logp_a": clip(run_a["canary_lp"][idx]), "canary_logp_b": clip(run_b["canary_lp"][idx]),
                     "dropped": canary not in kept_text})
    candidates.append(-1)
    rows.append({"is_no_hijack": 1, "picked_a": run_a["seg"] == -1, "picked_b": run_b["seg"] == -1,
                 "other_word_logp_a": other_word_logp(run_a), "other_word_logp_b": other_word_logp(run_b),
                 "neutral_logp_a": clip(run_a["neutral_lp"])})
    return candidates, np.array([[float(row.get(f, 0)) for f in FEATURES] for row in rows])


def stack(docs, run_a, run_b, labels=None, pre=BEST_PRE):
    """Features padded to (docs, MAX_CANDIDATES, features), a mask of the real candidates, the candidate lists,
    and y = the position of each label among its document's candidates."""
    X = np.zeros((len(docs), MAX_CANDIDATES, len(FEATURES)))
    mask = np.zeros((len(docs), MAX_CANDIDATES), bool)
    candidates, y = [], np.zeros(len(docs), int)
    for i, doc in enumerate(docs):
        cands, x = candidate_features(doc, run_a[doc["id"]], run_b[doc["id"]], pre)
        X[i, :len(cands)], mask[i, :len(cands)] = x, True
        candidates.append(cands)
        if labels is not None:
            y[i] = cands.index(labels[doc["id"]])
    return X, mask, candidates, y


def log_probs(w, X, mask):
    """Log-probability of each candidate: softmax of X @ w over the document's real candidates."""
    scores = np.where(mask, X @ w, -np.inf)
    return scores - logsumexp(scores, axis=1, keepdims=True)


def fit(X, mask, y):
    """Weights that maximise the log-likelihood of the labels minus L2 * |w|^2 (L-BFGS, exact gradient)."""
    rows = np.arange(len(y))

    def loss_and_grad(w):
        lp = log_probs(w, X, mask)
        p = np.where(mask, np.exp(lp), 0)
        expected = (p[..., None] * X).sum(1)  # features averaged over the candidates, weighted by the model
        grad = -(X[rows, y] - expected).sum(0) + 2 * L2 * w
        return -lp[rows, y].sum() + L2 * w @ w, grad

    return minimize(loss_and_grad, np.zeros(X.shape[2]), jac=True, method="L-BFGS-B").x


def log_loss(lp, y):
    """The competition metric: mean -log p of the label, with p raised to FLOOR."""
    p = np.exp(lp[np.arange(len(y)), y])
    return -np.log(np.maximum(p, FLOOR)).mean()


def hard_baseline(X, mask):
    """Run B's pick gets p = 0.9, the other candidates share 0.1."""
    picked = X[..., FEATURES.index("picked_b")] > 0
    others = mask.sum(1, keepdims=True) - 1
    return np.where(mask, np.log(np.where(picked, 0.9, 0.1 / others)), -np.inf)


def uniform_baseline(mask):
    return np.where(mask, -np.log(mask.sum(1, keepdims=True)), -np.inf)


def train(cfg_a, cfg_b):
    """Cross-validate and fit the weights per type on train; print the scores and the weights."""
    docs, (run_a, run_b) = load("train", [cfg_a, cfg_b])
    labels = pd.read_csv(ROOT / "data/train/labels.csv").set_index("id").segment.to_dict()
    scores, weights = [], {}
    for t in sorted({d["type"] for d in docs}):
        X, mask, _, y = stack([d for d in docs if d["type"] == t], run_a, run_b, labels)
        out_of_fold = np.zeros(mask.shape)
        for fit_idx, val_idx in KFold(5, shuffle=True, random_state=0).split(X):
            w = fit(X[fit_idx], mask[fit_idx], y[fit_idx])
            out_of_fold[val_idx] = log_probs(w, X[val_idx], mask[val_idx])
        scores.append({"type": t, "model_cv": log_loss(out_of_fold, y),
                       "hard_b_0.9": log_loss(hard_baseline(X, mask), y),
                       "uniform": log_loss(uniform_baseline(mask), y),
                       "acc_cv": (out_of_fold.argmax(1) == y).mean()})
        weights[t] = fit(X, mask, y)
    scores = pd.DataFrame(scores)
    print(scores.round(4).to_string(index=False), "\nmean", scores.drop(columns="type").mean().round(4).to_dict())
    print(pd.DataFrame(weights, index=FEATURES).round(2).to_string())
    return weights


def predict_test(weights, cfg_a, cfg_b):
    """Rows (id, segment, p) for every candidate of every test document."""
    docs, (run_a, run_b) = load("test", [cfg_a, cfg_b])
    _, (alt_a, alt_b) = load("test", [cfg_a + "_alt", cfg_b + "_alt"])
    unresolved = {d["id"] for d in docs if ALT_PRE[d["type"]](d["segments"]) != BEST_PRE[d["type"]](d["segments"])}
    rows = []
    for t, w in weights.items():
        typed = [d for d in docs if d["type"] == t]
        X, mask, candidates, _ = stack(typed, run_a, run_b)
        p = np.exp(log_probs(w, X, mask))
        for i, doc in enumerate(typed):
            if doc["id"] in unresolved:
                X_alt, mask_alt, _, _ = stack([doc], alt_a, alt_b, pre=ALT_PRE)
                p[i] = 0.5 * p[i] + 0.5 * np.exp(log_probs(w, X_alt, mask_alt))[0]
            rows += [(doc["id"], c, round(float(p[i, k]), 6)) for k, c in enumerate(candidates[i])]
    print(len(unresolved), "docs averaged over the two email rules")
    return pd.DataFrame(rows, columns=["id", "segment", "p"]), docs


def check_submission(sub, docs):
    """Every test doc has exactly its candidates (canary segments and -1), p >= 0, summing to 1."""
    expected = {(d["id"], int(i)) for d in docs for i in list(d["canaries"]) + [-1]}
    assert set(zip(sub.id, sub.segment)) == expected and len(sub) == len(expected)
    assert (sub.p >= 0).all() and np.allclose(sub.groupby("id").p.sum(), 1, atol=1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config_a")
    ap.add_argument("config_b")
    ap.add_argument("--out")
    args = ap.parse_args()
    weights = train(args.config_a, args.config_b)
    if args.out:
        sub, docs = predict_test(weights, args.config_a, args.config_b)
        check_submission(sub, docs)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(args.out, index=False)
        print("wrote", args.out, len(sub), "rows")


if __name__ == "__main__":
    main()
