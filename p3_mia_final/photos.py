"""Watson reference loss and the paired measurements used only for photographers."""

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from openbumas import BUMASMini, caption_example, load_image


def caption_nll(
    model: torch.nn.Module,
    example: Tuple[List[int], List[int]],
    image: Optional[Float[torch.Tensor, "patch dim"]],
    pad: int,
) -> torch.Tensor:
    device = model.get_input_embeddings().weight.device
    ids, labels = (torch.tensor(x, device=device) for x in example)
    ids = rearrange(ids, "t -> 1 t")
    emb = model.get_input_embeddings()(ids)
    if image is not None:
        emb = emb.masked_scatter(rearrange(ids == pad, "b t -> b t 1"), image)
    h = model.model(
        inputs_embeds=emb, attention_mask=torch.ones_like(ids), use_cache=False
    ).last_hidden_state
    selected = labels[1:] != -100
    logits = model.lm_head(h[0, :-1][selected]).float()
    return F.cross_entropy(logits, labels[1:][selected], reduction="none")


def without_prefix(example: Tuple[List[int], List[int]]) -> Tuple[List[int], List[int]]:
    ids = [token for token in example[1] if token != -100]
    return ids, ids


def measure_photo(
    target: BUMASMini,
    reference: BUMASMini,
    row: Dict,
    pool: List[Dict],
    data_dir: Path,
    device: str,
) -> Tuple[Dict, Optional[Dict]]:
    pixels = rearrange(load_image(data_dir / row["image"]), "c h w -> 1 c h w").to(
        device
    )
    example = caption_example(target.tok, row["caption"])
    pad = target.image_pad_id

    with torch.no_grad():
        image = target.encode_images(pixels)[0]
        original = caption_nll(target.llm, example, image, pad)
        ref = caption_nll(
            reference.llm, example, reference.encode_images(pixels)[0], pad
        )
        raw = dict(img=(-original).tolist(), r_img=(-ref).tolist())
        if row["source_type"] != "photographer":
            return raw, None

        gray = torch.zeros_like(pixels)
        raw.update(
            gray=(
                -caption_nll(target.llm, example, target.encode_images(gray)[0], pad)
            ).tolist(),
            r_gray=(
                -caption_nll(
                    reference.llm, example, reference.encode_images(gray)[0], pad
                )
            ).tolist(),
            base=(
                -caption_nll(reference.llm, without_prefix(example), None, pad)
            ).tolist(),
        )

        def loss(
            llm: torch.nn.Module,
            tokens: Tuple[List[int], List[int]],
            embedding: Optional[torch.Tensor],
        ) -> float:
            values = caption_nll(llm, tokens, embedding, pad).tolist()
            return sum(values) / len(values)

        rng = random.Random(row["id"])
        words = row["caption"].split()
        neigh_t, neigh_b = [], []
        for k in range(4):
            edited = words.copy()
            i = rng.randrange(len(edited) - 1)
            if k % 2:
                edited[i], edited[i + 1] = edited[i + 1], edited[i]
            else:
                del edited[i]
            tokens = caption_example(target.tok, " ".join(edited))
            neigh_t.append(loss(target.llm, tokens, image))
            neigh_b.append(loss(reference.llm, without_prefix(tokens), None))

        changed = dict(
            hflip=pixels.flip(-1),
            crop=F.interpolate(
                pixels[:, :, 11:-11, 11:-11],
                size=224,
                mode="bicubic",
                align_corners=False,
            ),
            shift=pixels.roll((8, 8), dims=(-2, -1)),
        )
        aug = {
            k: loss(target.llm, example, target.encode_images(p)[0])
            for k, p in changed.items()
        }
        other = []
        for r in rng.sample([r for r in pool if r["id"] != row["id"]], 5):
            p = rearrange(load_image(data_dir / r["image"]), "c h w -> 1 c h w").to(
                device
            )
            other.append(loss(target.llm, example, target.encode_images(p)[0]))

    target.zero_grad(set_to_none=True)
    embedding = target.encode_images(pixels)[0]
    embedding.retain_grad()
    caption_nll(target.llm, example, embedding, pad).mean().backward()
    grad = {"image": embedding.grad.norm().item()}
    for name in ("connector", "llm"):
        params = getattr(target, name).parameters()
        grad[name] = torch.sqrt(
            sum(p.grad.float().square().sum() for p in params if p.grad is not None)
        ).item()
    target.zero_grad(set_to_none=True)
    return raw, dict(aug=aug, other=other, neigh_t=neigh_t, neigh_b=neigh_b, grad=grad)
