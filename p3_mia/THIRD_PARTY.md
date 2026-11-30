# Method and code attribution

`mink.py` preserves the Min-K%++ equations adapted from
[zjysteven/mink-plus-plus](https://github.com/zjysteven/mink-plus-plus),
commit `5596c65dd7d5ca767c0efa80cbebf76f2e56d0a2`.
The upstream MIT license is retained in `MINK_LICENSE`.

`model/openbumas.py` and `model/MODEL_CARD.md` are the original task-supplied
implementation and documentation, retained unchanged. This repository does not
relicense those files or redistribute model weights or training data.

The reference-based MIA feature is the mean log-likelihood ratio against the
original Qwen3-0.6B-Base. Photo scoring uses the loss-based MIA baseline on the
caption conditioned on its image. COMPASS and MaxRényi are not used in this
submission implementation.
