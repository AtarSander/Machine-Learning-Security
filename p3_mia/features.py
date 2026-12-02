"""Feature extraction with the task's original tokenization and model."""

import math
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Int
from torch import Tensor
from mink import token_statistics, score_statistics
from model.openbumas import caption_example, text_example, load_image


@torch.inference_mode()
def caption_loss(
    model: Any,
    ids: Int[Tensor, "1 t"],
    labels: Int[Tensor, "1 t"],
    pixels: Tensor,
    chunk: int,
) -> Tuple[float, int]:
    embeddings = model.llm.get_input_embeddings()(ids)
    image = model.encode_images(pixels).to(embeddings.dtype)
    image_mask = ids == model.image_pad_id
    assert int(image_mask.sum()) == 49
    assert bool((labels[image_mask] == -100).all())
    embeddings = embeddings.masked_scatter(
        rearrange(image_mask, "b t -> b t 1"),
        rearrange(image, "b t d -> (b t) d"),
    )
    hidden = model.llm.model(
        inputs_embeds=embeddings,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
    ).last_hidden_state
    targets = labels[0, 1:]
    selected = targets != -100
    h, y = hidden[0, :-1][selected], targets[selected]
    assert len(y) > 0
    values = [
        F.cross_entropy(
            model.llm.lm_head(h[a : a + chunk]).float(),
            y[a : a + chunk],
            reduction="none",
        )
        for a in range(0, len(y), chunk)
    ]
    return float(torch.cat(values).mean().cpu()), len(y)


@torch.inference_mode()
def photo_features(model: Any, rows: List[Dict], cfg: Any) -> List[Dict]:
    result = []
    for row in rows:
        ids, labels = caption_example(
            model.tok, row["caption"], max_len=cfg.caption_max_len
        )
        x = rearrange(torch.tensor(ids, device=cfg.device), "t -> 1 t")
        y = rearrange(torch.tensor(labels, device=cfg.device), "t -> 1 t")
        pixels = rearrange(
            load_image(Path(cfg.data_dir) / row["image"]), "c h w -> 1 c h w"
        ).to(cfg.device)
        nll, count = caption_loss(model, x, y, pixels, cfg.token_chunk)
        result.append(
            dict(
                id=row["id"],
                kind="photo",
                source_type=row["source_type"],
                source=row["source"],
                nll=nll,
                caption_tokens=count,
            )
        )
    return result


@torch.inference_mode()
def text_features(
    llm: Any, tokens: List[List[int]], cfg: Any, target: bool
) -> List[Dict]:
    result = []
    for ids in tokens:
        x = rearrange(torch.tensor(ids, device=cfg.device), "t -> 1 t")
        hidden = llm.model(
            input_ids=x, attention_mask=torch.ones_like(x), use_cache=False
        ).last_hidden_state
        logps, mus, variances = [], [], []
        for a in range(0, len(ids) - 1, cfg.token_chunk):
            b = min(a + cfg.token_chunk, len(ids) - 1)
            logits = llm.lm_head(hidden[0, a:b]).float()
            if target:
                lp, mu, var = token_statistics(logits, x[0, a + 1 : b + 1])
                mus.append(mu.cpu().numpy())
                variances.append(var.cpu().numpy())
            else:
                lp = F.log_softmax(logits, -1).gather(
                    -1, rearrange(x[0, a + 1 : b + 1], "t -> t 1")
                )[:, 0]
            logps.append(lp.cpu().numpy())
        lp = np.concatenate(logps)
        record = dict(mean_nll=-float(np.mean(lp)), used_tokens=len(ids))
        if target:
            record["minkpp_70"] = score_statistics(
                lp, np.concatenate(mus), np.concatenate(variances), [0.7]
            )["scores"]["minkpp_70"]
            if record["minkpp_70"] is None:
                raise ValueError(
                    "Undefined Min-K++ statistic; refusing to replace it with a score"
                )
        result.append(record)
    return result


def zlib_ratio(text: str, target_mean_nll: float, used_tokens: int) -> float:
    """Total target NLL over zlib-compressed bytes of the text (Carlini et al. 2021)."""
    return target_mean_nll * used_tokens / len(zlib.compress(text.strip().encode()))


def join_text(rows: List[Dict], target: List[Dict], base: List[Dict]) -> List[Dict]:
    return [
        dict(
            id=r["id"],
            kind="text",
            source_type=r["source_type"],
            source=r["source"],
            ref=b["mean_nll"] - t["mean_nll"],
            minkpp_70=t["minkpp_70"],
            log1p_used_tokens=math.log1p(t["used_tokens"]),
            target_mean_nll=t["mean_nll"],
            base_mean_nll=b["mean_nll"],
            used_tokens=t["used_tokens"],
            zlib_ratio=zlib_ratio(r["text"], t["mean_nll"], t["used_tokens"]),
        )
        for r, t, b in zip(rows, target, base)
    ]
