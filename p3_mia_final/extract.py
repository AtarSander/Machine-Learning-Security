"""Model measurements for the released scorer."""

import copy
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from einops import rearrange, reduce
from jaxtyping import Float, Int
from omegaconf import DictConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

from openbumas import BUMASMini, text_example
from photos import measure_photo


@torch.inference_mode()
def text_tokens(
    model: torch.nn.Module,
    sequences: List[List[int]],
    device: str,
    pad: int,
    mink: bool = False,
    top: bool = False,
) -> List[Tuple[np.ndarray, Optional[float], List[int]]]:
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, sequence in enumerate(sequences):
        ids[i, : len(sequence)] = torch.tensor(sequence, device=device)
        mask[i, : len(sequence)] = 1
    hidden = model.model(
        input_ids=ids, attention_mask=mask, use_cache=False
    ).last_hidden_state
    result = []
    for i, sequence in enumerate(sequences):
        lp, standardized, argmax = [], [], []
        for start in range(0, len(sequence) - 1, 32):
            end = min(start + 32, len(sequence) - 1)
            logits: Float[torch.Tensor, "token vocab"] = model.lm_head(
                hidden[i, start:end]
            ).float()
            labels: Int[torch.Tensor, "token"] = ids[i, start + 1 : end + 1]
            logp = logits.log_softmax(-1)
            observed = logp.gather(-1, rearrange(labels, "t -> t 1"))[:, 0]
            lp.append(observed.cpu().numpy())
            if mink:
                p = logits.softmax(-1)
                mean = reduce(p * logp, "t v -> t", "sum")
                variance = reduce(p * logp.square(), "t v -> t", "sum") - mean.square()
                standardized.append(
                    (observed.cpu().numpy() - mean.cpu().numpy())
                    / np.sqrt(variance.cpu().numpy())
                )
            if top:
                argmax.extend(logits.argmax(-1).cpu().tolist())
        score = None
        if mink:
            z = np.concatenate(standardized)
            score = float(np.sort(z)[: int(0.7 * len(z))].mean())
        result.append((np.concatenate(lp), score, argmax))
    return result


def extract_signals(cfg: DictConfig, test: List[Dict], known: List[Dict]) -> Dict:
    device = cfg.device
    data = Path(cfg.data_dir)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    target = BUMASMini.load(data / "model", dtype=torch.float32).eval().to(device)
    target.llm.set_attn_implementation("eager")
    base = (
        AutoModelForCausalLM.from_pretrained(
            cfg.base_dir,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    tok = target.tok
    if (
        tok.get_vocab()
        != AutoTokenizer.from_pretrained(
            cfg.base_dir, local_files_only=True
        ).get_vocab()
    ):
        raise ValueError("Target and reference vocabularies differ")
    connector = copy.deepcopy(target.connector)
    connector.load_state_dict(
        torch.load(cfg.reference_path, map_location=device, weights_only=True)
    )
    ref = BUMASMini(base, target.vision, connector, tok).eval()

    signals = {k: {} for k in ("text", "forum", "photos", "views")}
    forum = []
    for r in test:
        if r["kind"] != "text":
            continue
        ids = text_example(tok, r["text"])[0]
        t, mink, _ = text_tokens(
            target.llm, [ids], device, tok.pad_token_id, mink=True
        )[0]
        b, _, _ = text_tokens(base, [ids], device, tok.pad_token_id)[0]
        nll_t, nll_b = -float(t.mean()), -float(b.mean())
        signals["text"][r["id"]] = dict(
            ref=nll_b - nll_t,
            minkpp_70=mink,
            log1p_used_tokens=math.log1p(len(ids)),
            base_mean_nll=nll_b,
        )
        if r["source_type"] == "forum post":
            forum.append((r["id"], ids))

    # The forum token model used length-sorted, right-padded batches of 16.
    forum.sort(key=lambda item: (len(item[1]), item[0]))
    for j in range(0, len(forum), 16):
        batch = forum[j : j + 16]
        seq = [ids for _, ids in batch]
        t = text_tokens(target.llm, seq, device, tok.pad_token_id, top=True)
        b = text_tokens(base, seq, device, tok.pad_token_id)
        for (key, ids), (lp, _, pred), (bp, _, _) in zip(batch, t, b):
            signals["forum"][key] = dict(
                token_ids=ids,
                target_logp=lp,
                base_logp=bp,
                errors=np.asarray(pred) != ids[1:],
            )

    # The released negative-image sampling pool used known then test in manifest order.
    photographers = {}
    for r in known + test:
        if r["source_type"] == "photographer":
            photographers.setdefault(r["source"], []).append(r)
    for r in test:
        if r["kind"] == "photo":
            raw, views = measure_photo(
                target, ref, r, photographers.get(r["source"], []), data, device
            )
            signals["photos"][r["id"]] = raw
            if views is not None:
                signals["views"][r["id"]] = views
    return signals
