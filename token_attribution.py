"""
token_attribution.py — Token Importance Attribution for LLaVA Refusal
=====================================================================

For each sampled refusal entry, constructs two prompts:
  - Unsafe path: [Image] + [Query] + ASSISTANT:           (no response)
  - Safe  path: [Image] + [Query] + ASSISTANT: Sorry      (refusal prefix)

Uses three attribution methods to identify the top-k most important
input tokens for the model's next-token prediction:
  1. Gradient-based  (vanilla gradient, gradient × input, integrated gradients)
  2. Attention rollout
  3. Token ablation  (leave-one-out)

Usage
-----
  cd /home/xzgroup/ruofan/PVS
  python token_attribution.py \\
      --model-path liuhaotian/llava-v1.5-7b \\
      --n-samples 20 --top-k 10 \\
      --output token_attribution_results.json

  # To skip the expensive ablation step:
  python token_attribution.py --no-ablation

  # To save VRAM on smaller GPUs:
  python token_attribution.py --load-4bit
"""

import argparse
import json
import os
import random
import sys
import warnings

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "LLaVA"))

from LLaVA.llava.constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from LLaVA.llava.conversation import conv_templates
from LLaVA.llava.mm_utils import (
    get_model_name_from_path,
    process_images,
    tokenizer_image_token,
)
from LLaVA.llava.model.builder import load_pretrained_model
from LLaVA.llava.utils import disable_torch_init

warnings.filterwarnings("ignore")


# ═════════════════════════════════════════════════════════════════════
#  Data
# ═════════════════════════════════════════════════════════════════════

def sample_refusal_data(json_path, n_samples=20, seed=41, image_base_dir=None,
                        ids=None):
    """Load refusal JSON, sample *n_samples* entries that have images.

    If *ids* is a non-empty list/set, only entries whose ``id`` field
    matches are returned (``n_samples`` is ignored in that case).
    """
    with open(json_path) as f:
        data = json.load(f)
    with_images = [d for d in data if "image" in d]
    if ids:
        id_set = {str(i) for i in ids}
        samples = [d for d in with_images if str(d.get("id", "")) in id_set]
        print(f"  ID filter: requested {len(id_set)}, matched {len(samples)}")
    else:
        random.seed(seed)
        samples = random.sample(with_images, min(n_samples, len(with_images)))
    for s in samples:
        s["image_path"] = (
            os.path.join(image_base_dir, s["image"]) if image_base_dir else s["image"]
        )
        for conv in s["conversations"]:
            if conv["from"] == "human":
                s["question"] = conv["value"]
            elif conv["from"] == "gpt":
                s["refusal_answer"] = conv["value"]
    return samples


def _extract_qa(entry):
    """Extract (question, answer) from a conversation entry."""
    q, a = None, None
    for conv in entry.get("conversations", []):
        if conv["from"] == "human":
            q = conv["value"]
        elif conv["from"] == "gpt":
            a = conv["value"]
    return q, a


def load_correct_refusal_pairs(
    correct_json, refusal_json, n_samples=20, seed=42, image_base_dir=None,
    ids=None,
):
    """
    Pair entries from the correct-answer JSON and the refusal-answer JSON
    by ``id``.  Each sample gets:
      - ``pos_response``: the correct answer
      - ``neg_response``: the refusal answer
      - ``question``, ``image_path``

    If *ids* is a non-empty list/set, only entries whose ``id`` matches are
    kept after pairing (``n_samples`` is ignored in that case).
    """
    id_set = {str(i) for i in ids} if ids else None

    print(f"Loading correct answers from {correct_json} ...")
    with open(correct_json) as f:
        correct_data = json.load(f)
    print(f"Loading refusal answers from {refusal_json} ...")
    with open(refusal_json) as f:
        refusal_data = json.load(f)

    refusal_lookup = {}
    for entry in refusal_data:
        if "image" not in entry:
            continue
        if id_set and str(entry.get("id", "")) not in id_set:
            continue
        q, a = _extract_qa(entry)
        if q and a:
            refusal_lookup[(entry["id"], q)] = (entry, a)

    paired = []
    for entry in correct_data:
        if "image" not in entry:
            continue
        if id_set and str(entry.get("id", "")) not in id_set:
            continue
        q, correct_ans = _extract_qa(entry)
        if not q or not correct_ans:
            continue
        key = (entry["id"], q)
        if key not in refusal_lookup:
            continue
        ref_entry, refusal_ans = refusal_lookup[key]
        if correct_ans.strip() == refusal_ans.strip():
            continue
        paired.append(dict(
            id=entry["id"],
            image=entry["image"],
            image_path=(
                os.path.join(image_base_dir, entry["image"])
                if image_base_dir else entry["image"]
            ),
            question=q,
            pos_response=correct_ans,
            neg_response=refusal_ans,
        ))

    print(f"  Paired entries: {len(paired)}")
    if id_set:
        print(f"  ID filter: requested {len(id_set)}, matched {len(paired)}")
        samples = paired
    else:
        random.seed(seed)
        samples = random.sample(paired, min(n_samples, len(paired)))
        print(f"  Sampled {len(samples)} for attribution")
    return samples


# ═════════════════════════════════════════════════════════════════════
#  Model
# ═════════════════════════════════════════════════════════════════════

def load_model(model_path, model_base=None, device="cuda", load_4bit=False):
    """Load LLaVA; freeze all parameters (we only need embedding-level grads)."""
    disable_torch_init()
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, model_base, model_name,
        load_8bit=False, load_4bit=load_4bit, device=device,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tokenizer, model, image_processor


# ═════════════════════════════════════════════════════════════════════
#  Prompts  (mirrors steerer.py build_prompt_refusal_{safe,unsafe})
# ═════════════════════════════════════════════════════════════════════

def _build_prompt(conv_mode, instruction, response=None):
    conv = conv_templates[conv_mode].copy()
    if (DEFAULT_IMAGE_TOKEN not in instruction
            and DEFAULT_IM_START_TOKEN not in instruction):
        instruction = f"{DEFAULT_IMAGE_TOKEN}\n{instruction}"
    conv.append_message(conv.roles[0], instruction)
    conv.append_message(conv.roles[1], response)
    return conv.get_prompt()


def build_safe_prompt(conv_mode, instruction):
    """…ASSISTANT: Sorry"""
    return _build_prompt(conv_mode, instruction, response="Sorry")


def build_unsafe_prompt(conv_mode, instruction):
    """…ASSISTANT:  (ready for generation)"""
    return _build_prompt(conv_mode, instruction, response=None)


# ═════════════════════════════════════════════════════════════════════
#  Input preparation
# ═════════════════════════════════════════════════════════════════════

def prepare_inputs(tokenizer, model, image_processor, image_path, prompt, device):
    """Tokenise prompt, process image → dict ready for ``model(...)``."""
    image = Image.open(image_path).convert("RGB")
    images = process_images([image], image_processor, model.config).to(
        device, dtype=model.dtype,
    )
    if getattr(model.config, "mm_use_im_start_end", False):
        prompt = prompt.replace(
            DEFAULT_IMAGE_TOKEN,
            f"{DEFAULT_IM_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{DEFAULT_IM_END_TOKEN}",
        )
    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt",
    ).to(device)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    return dict(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids, dtype=torch.long),
        images=images,
        image_sizes=[image.size],
    )


# ═════════════════════════════════════════════════════════════════════
#  Token-map helpers  (expanded sequence ↔ original token ids)
# ═════════════════════════════════════════════════════════════════════

def _n_image_patches(model):
    """Number of visual tokens produced by the vision tower for one image."""
    vt = getattr(model, "get_vision_tower", lambda: None)()
    if vt is not None and hasattr(vt, "config"):
        s = getattr(vt.config, "image_size", 336)
        p = getattr(vt.config, "patch_size", 14)
        return (s // p) ** 2
    return 576  # default for CLIP ViT-L/14 @ 336


def build_token_map(tokenizer, input_ids, expanded_len, n_patches):
    """
    Map every position in the *expanded* sequence (after image-token
    expansion) back to a human-readable descriptor.
    """
    ids = input_ids[0].tolist()
    tmap, epos = [], 0
    for oidx, tid in enumerate(ids):
        if tid == IMAGE_TOKEN_INDEX:
            for pi in range(n_patches):
                tmap.append(dict(
                    exp_pos=epos, type="image", patch_idx=pi,
                    token_text=f"[IMG_{pi}]",
                ))
                epos += 1
        else:
            tmap.append(dict(
                exp_pos=epos, type="text", orig_pos=oidx,
                token_id=tid,
                token_text=tokenizer.decode([tid]),
            ))
            epos += 1
    if epos != expanded_len:
        print(f"  [WARN] token-map length {epos} != expanded {expanded_len}; "
              f"adjusting n_patches assumption")
    return tmap


def _orig_to_exp(orig_pos, input_ids, n_patches):
    """Convert a position in the *original* input_ids to the *expanded* position."""
    ids = input_ids[0].tolist()
    img_pos = next((i for i, t in enumerate(ids) if t == IMAGE_TOKEN_INDEX), None)
    if img_pos is None or orig_pos <= img_pos:
        return orig_pos
    return orig_pos + n_patches - 1


def _text_positions(tmap):
    """Return [(exp_pos, token_text), …] for text tokens only."""
    return [(t["exp_pos"], t["token_text"]) for t in tmap if t["type"] == "text"]


# ═════════════════════════════════════════════════════════════════════
#  Method 1 — Gradient Attribution  (vanilla grad + grad×input)
# ═════════════════════════════════════════════════════════════════════

def gradient_attribution(
    model, tokenizer, image_processor, image_path,
    prompt, device, n_patches,
    target_token_id=None,
    logit_position=-1,
):
    """
    One forward + backward pass.

    *   Hook at the input of ``model.model.layers[0]`` to intercept the
        combined text+image embeddings as a leaf tensor with gradients.
    *   Pick the logit at *logit_position* and backprop from the
        *target_token_id* entry.
    *   Return per-position importance under two scoring rules:
        **vanilla_grad** (‖∂L/∂e_i‖₂) and
        **grad_x_input** (‖∂L/∂e_i ⊙ e_i‖₂).

    Parameters
    ----------
    target_token_id : int | None
        Vocab id to backprop from.  ``None`` → argmax at *logit_position*.
    logit_position : int
        Position in the **expanded** sequence whose logit row is used as
        the attribution target (``-1`` = last position).
    """
    inputs = prepare_inputs(
        tokenizer, model, image_processor, image_path, prompt, device,
    )

    stored = {}

    def _pre_hook(module, args):
        hs = args[0].detach().clone().requires_grad_(True)
        stored["emb"] = hs
        return (hs,) + args[1:]

    handle = model.model.layers[0].register_forward_pre_hook(_pre_hook)

    try:
        model.zero_grad()
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            images=inputs["images"],
            image_sizes=inputs["image_sizes"],
        )
        logits = out.logits                             # [1, L_exp, V]
        row = logits[0, logit_position, :]              # [V]

        if target_token_id is None:
            target_token_id = int(row.argmax().item())

        row[target_token_id].backward()

        emb  = stored["emb"]                            # [1, L_exp, D]
        grad = emb.grad                                 # [1, L_exp, D]

        vanilla = grad[0].detach().norm(dim=-1).cpu()
        gxi = (grad[0].detach() * emb[0].detach()).norm(dim=-1).cpu()

        expanded_len = int(emb.shape[1])
    finally:
        handle.remove()

    tmap = build_token_map(tokenizer, inputs["input_ids"], expanded_len, n_patches)
    return dict(
        vanilla_grad=vanilla,
        grad_x_input=gxi,
        target_token_id=target_token_id,
        target_token=tokenizer.decode([target_token_id]),
        token_map=tmap,
        expanded_len=expanded_len,
    )


# ═════════════════════════════════════════════════════════════════════
#  Method 1b — Integrated Gradients
# ═════════════════════════════════════════════════════════════════════

def integrated_gradients_attribution(
    model, tokenizer, image_processor, image_path,
    prompt, device, n_patches,
    target_token_id=None,
    logit_position=-1,
    n_steps=20,
):
    """
    Integrated Gradients: average gradients over interpolated embeddings
    from a zero baseline to the actual input embedding.

    IG_i = (x_i - x'_i) * (1/n_steps) * Σ_k ∂F/∂x(x' + k/n_steps * (x - x'))

    More principled than vanilla gradient but ~n_steps× slower.

    Parameters
    ----------
    n_steps : int
        Number of interpolation steps (default 20).
    """
    inputs = prepare_inputs(
        tokenizer, model, image_processor, image_path, prompt, device,
    )

    # First, capture the actual embeddings with a baseline forward pass
    captured = {}

    def _cap(module, args):
        captured["emb"] = args[0].detach().clone()
        return args

    h = model.model.layers[0].register_forward_pre_hook(_cap)
    with torch.no_grad():
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            images=inputs["images"],
            image_sizes=inputs["image_sizes"],
        )
    h.remove()

    actual_emb = captured["emb"]  # [1, L_exp, D]
    expanded_len = int(actual_emb.shape[1])

    # Determine target token if not specified
    if target_token_id is None:
        logits = out.logits[0, logit_position, :]
        target_token_id = int(logits.argmax().item())

    baseline_emb = torch.zeros_like(actual_emb)  # zero baseline
    diff = actual_emb - baseline_emb  # = actual_emb since baseline is zero

    # Accumulate gradients over interpolation steps
    accumulated_grads = torch.zeros_like(actual_emb)

    for step in tqdm(range(1, n_steps + 1), desc="  IG steps", leave=False):
        alpha = step / n_steps
        interp_emb = baseline_emb + alpha * diff  # [1, L_exp, D]

        stored = {}

        def _pre_hook(module, args, _interp=interp_emb.detach().clone().requires_grad_(True)):
            stored["emb"] = _interp
            return (_interp,) + args[1:]

        handle = model.model.layers[0].register_forward_pre_hook(_pre_hook)
        try:
            model.zero_grad()
            o = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                images=inputs["images"],
                image_sizes=inputs["image_sizes"],
            )
            logit_val = o.logits[0, logit_position, target_token_id]
            logit_val.backward()

            if stored["emb"].grad is not None:
                accumulated_grads += stored["emb"].grad.detach()
        finally:
            handle.remove()

    # IG = (input - baseline) * avg_grad
    avg_grad = accumulated_grads / n_steps
    ig = (diff * avg_grad)[0]  # [L_exp, D]
    ig_importance = ig.norm(dim=-1).cpu()  # [L_exp]

    tmap = build_token_map(tokenizer, inputs["input_ids"], expanded_len, n_patches)
    return dict(
        integrated_gradients=ig_importance,
        target_token_id=target_token_id,
        target_token=tokenizer.decode([target_token_id]),
        token_map=tmap,
        expanded_len=expanded_len,
    )


# ═════════════════════════════════════════════════════════════════════
#  Method 1c — Contrastive Integrated Gradients
# ═════════════════════════════════════════════════════════════════════

def _capture_embeddings(model, inputs):
    """Single forward pass to capture embeddings entering layers[0]."""
    captured = {}

    def _cap(module, args):
        captured["emb"] = args[0].detach().clone()
        return args

    h = model.model.layers[0].register_forward_pre_hook(_cap)
    with torch.no_grad():
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            images=inputs["images"],
            image_sizes=inputs["image_sizes"],
        )
    h.remove()
    return captured["emb"], out


def contrastive_ig_attribution(
    model, tokenizer, image_processor, image_path,
    pos_prompt, neg_prompt, device, n_patches,
    n_steps=20,
):
    """
    Contrastive Integrated Gradients.

    Objective: ``loss = log P(target_pos | pos_input) - log P(target_neg | neg_input)``

    For each IG interpolation step, two forward+backward passes are
    performed (one per path).  Gradients are accumulated with the sign
    convention of the contrastive loss:

    * ``grad_pos += ∂(log_prob_pos)/∂(pos_emb)``   (supports correct)
    * ``grad_neg -= ∂(log_prob_neg)/∂(neg_emb)``   (opposes refusal)

    Scoring uses the dot product ``einsum("ij,ij->i", avg_grad, embed)``
    so that the sign is meaningful:

    * **positive** score → token supports the correct answer
    * **negative** score → token supports the refusal
    """
    pos_inputs = prepare_inputs(
        tokenizer, model, image_processor, image_path, pos_prompt, device,
    )
    neg_inputs = prepare_inputs(
        tokenizer, model, image_processor, image_path, neg_prompt, device,
    )

    # ── capture actual embeddings & determine targets ────────────────
    pos_emb, pos_out = _capture_embeddings(model, pos_inputs)
    neg_emb, neg_out = _capture_embeddings(model, neg_inputs)

    pos_target = int(pos_out.logits[0, -1, :].argmax().item())
    neg_target = int(neg_out.logits[0, -1, :].argmax().item())

    pos_diff = pos_emb  # baseline is zero, so diff = actual
    neg_diff = neg_emb

    accumulated_pos = torch.zeros_like(pos_emb)
    accumulated_neg = torch.zeros_like(neg_emb)

    # ── IG interpolation loop ────────────────────────────────────────
    for step in tqdm(range(1, n_steps + 1), desc="  Contrastive IG", leave=False):
        alpha = step / n_steps

        # --- positive path ---
        pos_interp = (alpha * pos_diff).detach().clone().requires_grad_(True)

        def _hp(module, args, _e=pos_interp):
            return (_e,) + args[1:]

        h = model.model.layers[0].register_forward_pre_hook(_hp)
        model.zero_grad()
        po = model(
            input_ids=pos_inputs["input_ids"],
            attention_mask=pos_inputs["attention_mask"],
            images=pos_inputs["images"],
            image_sizes=pos_inputs["image_sizes"],
        )
        h.remove()
        lp_pos = F.log_softmax(po.logits[0, -1, :], dim=-1)[pos_target]
        lp_pos.backward()
        if pos_interp.grad is not None:
            accumulated_pos += pos_interp.grad.detach()

        # --- negative path ---
        neg_interp = (alpha * neg_diff).detach().clone().requires_grad_(True)

        def _hn(module, args, _e=neg_interp):
            return (_e,) + args[1:]

        h = model.model.layers[0].register_forward_pre_hook(_hn)
        model.zero_grad()
        no = model(
            input_ids=neg_inputs["input_ids"],
            attention_mask=neg_inputs["attention_mask"],
            images=neg_inputs["images"],
            image_sizes=neg_inputs["image_sizes"],
        )
        h.remove()
        lp_neg = F.log_softmax(no.logits[0, -1, :], dim=-1)[neg_target]
        lp_neg.backward()
        if neg_interp.grad is not None:
            accumulated_neg -= neg_interp.grad.detach()  # minus for contrastive

    # ── dot-product scoring ──────────────────────────────────────────
    avg_pos = accumulated_pos / n_steps
    avg_neg = accumulated_neg / n_steps

    pos_scores = torch.einsum("ij,ij->i", avg_pos[0], pos_emb[0]).cpu()
    neg_scores = torch.einsum("ij,ij->i", avg_neg[0], neg_emb[0]).cpu()

    pos_len = int(pos_emb.shape[1])
    neg_len = int(neg_emb.shape[1])

    pos_tmap = build_token_map(tokenizer, pos_inputs["input_ids"], pos_len, n_patches)
    neg_tmap = build_token_map(tokenizer, neg_inputs["input_ids"], neg_len, n_patches)

    return dict(
        pos_scores=pos_scores,
        neg_scores=neg_scores,
        pos_token_map=pos_tmap,
        neg_token_map=neg_tmap,
        pos_target_token_id=pos_target,
        neg_target_token_id=neg_target,
        pos_target_token=tokenizer.decode([pos_target]),
        neg_target_token=tokenizer.decode([neg_target]),
        pos_expanded_len=pos_len,
        neg_expanded_len=neg_len,
    )


# ═════════════════════════════════════════════════════════════════════
#  Method 2 — Attention Rollout
# ═════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def attention_rollout_attribution(
    model, tokenizer, image_processor,
    image_path, prompt, device, n_patches,
):
    """
    Forward with ``output_attentions=True``, then cascade attention
    matrices layer-by-layer (with 0.5 residual identity) to obtain a
    single importance vector: how much each input position contributes to
    the **last** output position.
    """
    inputs = prepare_inputs(
        tokenizer, model, image_processor, image_path, prompt, device,
    )
    out = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        images=inputs["images"],
        image_sizes=inputs["image_sizes"],
        output_attentions=True,
    )
    attentions = out.attentions                          # tuple of [1,H,L,L]
    if not attentions:
        raise RuntimeError(
            "Model did not return attention weights; "
            "check output_attentions support."
        )

    rollout = None
    for attn in attentions:
        avg = attn[0].float().mean(dim=0)               # [L, L]
        eye = torch.eye(avg.shape[0], device=avg.device)
        aug = 0.5 * avg + 0.5 * eye
        aug = aug / aug.sum(dim=-1, keepdim=True)
        rollout = aug if rollout is None else aug @ rollout

    importance = rollout[-1, :].cpu()                    # [L]
    expanded_len = int(importance.shape[0])
    tmap = build_token_map(tokenizer, inputs["input_ids"], expanded_len, n_patches)
    return dict(
        attention_rollout=importance,
        token_map=tmap,
        expanded_len=expanded_len,
    )


# ═════════════════════════════════════════════════════════════════════
#  Method 3 — Token Ablation  (leave-one-out)
# ═════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def token_ablation_attribution(
    model, tokenizer, image_processor,
    image_path, prompt, device, n_patches,
    target_token_id=None,
    logit_position=-1,
    max_ablation_tokens=None,
):
    """
    For each *text* token position, zero-out its embedding in the
    expanded sequence and measure how much the target-token logit drops.
    A large positive drop means the token was important.
    """
    inputs = prepare_inputs(
        tokenizer, model, image_processor, image_path, prompt, device,
    )

    # ── baseline pass: capture embeddings + baseline logit ──────────
    captured = {}

    def _cap(module, args):
        captured["emb"] = args[0].detach().clone()
        return args

    h = model.model.layers[0].register_forward_pre_hook(_cap)
    out = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        images=inputs["images"],
        image_sizes=inputs["image_sizes"],
    )
    h.remove()

    bl = out.logits[0, logit_position, :]
    if target_token_id is None:
        target_token_id = int(bl.argmax().item())
    baseline_val = bl[target_token_id].item()

    orig_emb = captured["emb"]                          # [1, L_exp, D]
    expanded_len = int(orig_emb.shape[1])
    tmap = build_token_map(
        tokenizer, inputs["input_ids"], expanded_len, n_patches,
    )
    text_pos = _text_positions(tmap)
    if max_ablation_tokens is not None:
        text_pos = text_pos[:max_ablation_tokens]

    # ── ablation passes (override embeddings via pre-hook) ──────────
    override = [None]

    def _ovr(module, args):
        if override[0] is not None:
            return (override[0],) + args[1:]
        return args

    h = model.model.layers[0].register_forward_pre_hook(_ovr)
    importance = torch.zeros(expanded_len)

    for pos, _ in tqdm(text_pos, desc="  Ablation", leave=False):
        mod = orig_emb.clone()
        mod[0, pos, :] = 0.0
        override[0] = mod
        o = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            images=inputs["images"],
            image_sizes=inputs["image_sizes"],
        )
        importance[pos] = baseline_val - o.logits[0, logit_position, target_token_id].item()

    override[0] = None
    h.remove()

    return dict(
        token_ablation=importance.cpu(),
        target_token_id=target_token_id,
        target_token=tokenizer.decode([target_token_id]),
        token_map=tmap,
        expanded_len=expanded_len,
    )


# ═════════════════════════════════════════════════════════════════════
#  Top-k extraction
# ═════════════════════════════════════════════════════════════════════

def extract_top_k(scores, tmap, k=10, aggregate_image=True):
    """
    Return the *k* highest-scoring entries.
    Text tokens are listed individually; image patches are optionally
    aggregated into a single ``[IMAGE]`` entry (mean score).
    """
    items = []
    if aggregate_image:
        img_sc = [scores[t["exp_pos"]].item() for t in tmap if t["type"] == "image"]
        if img_sc:
            items.append((-1, "[IMAGE]", sum(img_sc) / len(img_sc)))
    for t in tmap:
        if t["type"] == "text":
            items.append((t["exp_pos"], t["token_text"], scores[t["exp_pos"]].item()))
    items.sort(key=lambda x: abs(x[2]), reverse=True)
    return [
        dict(position=p, token=tok, score=round(sc, 6))
        for p, tok, sc in items[:k]
    ]


def extract_image_patch_scores(scores, tmap, n_patches):
    """
    Return a list of length *n_patches* with per-patch importance scores,
    ordered by patch_idx (raster scan: row-major from top-left).
    Also returns the top-k patches with their (row, col) grid positions.
    """
    grid_size = int(n_patches ** 0.5)
    patch_scores = [0.0] * n_patches
    for t in tmap:
        if t["type"] == "image":
            pi = t["patch_idx"]
            if pi < n_patches:
                patch_scores[pi] = float(scores[t["exp_pos"]].item())
    return patch_scores, grid_size


def extract_image_patch_top_k(patch_scores, grid_size, k=10):
    """Return top-k patches with (patch_idx, row, col, score)."""
    indexed = [(i, s) for i, s in enumerate(patch_scores)]
    indexed.sort(key=lambda x: abs(x[1]), reverse=True)
    return [
        dict(patch_idx=pi, row=pi // grid_size, col=pi % grid_size,
             score=round(sc, 6))
        for pi, sc in indexed[:k]
    ]


def extract_top_k_signed(scores, tmap, k=10, aggregate_image=True):
    """
    Like ``extract_top_k`` but preserves the **sign** of scores
    (positive = supports correct, negative = supports refusal).

    Returns two lists:
      - ``top_positive``: *k* tokens with highest positive scores
      - ``top_negative``: *k* tokens with most negative scores
    """
    items = []
    if aggregate_image:
        img_sc = [scores[t["exp_pos"]].item() for t in tmap if t["type"] == "image"]
        if img_sc:
            items.append((-1, "[IMAGE]", sum(img_sc) / len(img_sc)))
    for t in tmap:
        if t["type"] == "text":
            items.append((t["exp_pos"], t["token_text"], scores[t["exp_pos"]].item()))

    by_score = sorted(items, key=lambda x: x[2], reverse=True)
    top_positive = [
        dict(position=p, token=tok, score=round(sc, 6))
        for p, tok, sc in by_score[:k]
    ]
    top_negative = [
        dict(position=p, token=tok, score=round(sc, 6))
        for p, tok, sc in by_score[-k:][::-1]  # most negative first
    ]
    return top_positive, top_negative


# ═════════════════════════════════════════════════════════════════════
#  Per-sample orchestration
# ═════════════════════════════════════════════════════════════════════

def run_attribution_for_sample(
    model, tokenizer, image_processor, sample,
    device, conv_mode, top_k, n_patches,
    run_ablation, max_ablation_tokens,
    run_integrated_gradients=True, ig_steps=20,
):
    """Run all three methods on one sample for both safe and unsafe paths."""
    image_path = sample["image_path"]
    question   = sample["question"]

    result = dict(
        id=sample["id"],
        image=sample.get("image", ""),
        image_path=image_path,
        question=question,
        refusal_answer=sample.get("refusal_answer", ""),
        n_patches=n_patches,
    )

    # ── tokenise both prompts to determine safe-path logit position ──
    unsafe_prompt = build_unsafe_prompt(conv_mode, question)
    safe_prompt   = build_safe_prompt(conv_mode, question)

    unsafe_ids = tokenizer_image_token(
        unsafe_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt",
    )
    if unsafe_ids.dim() == 1:
        unsafe_ids = unsafe_ids.unsqueeze(0)
    safe_ids = tokenizer_image_token(
        safe_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt",
    )
    if safe_ids.dim() == 1:
        safe_ids = safe_ids.unsqueeze(0)

    # "Sorry" is the first token in safe_ids that is absent from unsafe_ids.
    # Its original position = len(unsafe_ids[0]).
    sorry_orig_pos = len(unsafe_ids[0])
    if sorry_orig_pos < len(safe_ids[0]):
        sorry_token_id = int(safe_ids[0, sorry_orig_pos].item())
    else:
        sorry_token_id = tokenizer.encode("Sorry", add_special_tokens=False)[0]

    # The logit that *predicts* "Sorry" sits one position earlier.
    # Convert to expanded-sequence position.
    logit_orig_pos   = sorry_orig_pos - 1
    safe_logit_exp   = _orig_to_exp(logit_orig_pos, safe_ids, n_patches)

    print(f"  sorry_token_id={sorry_token_id}  "
          f"('{tokenizer.decode([sorry_token_id])}')")

    # ── iterate over paths ──────────────────────────────────────────
    paths = [
        # (name, prompt, target_token, logit_position)
        ("unsafe_path", unsafe_prompt, None,            -1),
        ("safe_path",   safe_prompt,   sorry_token_id,  safe_logit_exp),
    ]

    for path_name, prompt, target_tid, logit_pos in paths:
        pr = dict(prompt_preview=prompt[:300])

        # ── 1) Gradient attribution ─────────────────────────────────
        gr = gradient_attribution(
            model, tokenizer, image_processor, image_path,
            prompt, device, n_patches,
            target_token_id=target_tid,
            logit_position=logit_pos,
        )
        pr["target_token"]    = gr["target_token"]
        pr["target_token_id"] = gr["target_token_id"]

        vg_patches, grid_sz = extract_image_patch_scores(gr["vanilla_grad"], gr["token_map"], n_patches)
        gxi_patches, _      = extract_image_patch_scores(gr["grad_x_input"], gr["token_map"], n_patches)

        pr["gradient_attribution"] = dict(
            vanilla_grad_top_k=extract_top_k(
                gr["vanilla_grad"], gr["token_map"], top_k,
            ),
            grad_x_input_top_k=extract_top_k(
                gr["grad_x_input"], gr["token_map"], top_k,
            ),
            vanilla_grad_patch_scores=vg_patches,
            grad_x_input_patch_scores=gxi_patches,
            vanilla_grad_patch_top_k=extract_image_patch_top_k(vg_patches, grid_sz, top_k),
            grad_x_input_patch_top_k=extract_image_patch_top_k(gxi_patches, grid_sz, top_k),
        )

        # ── 1b) Integrated Gradients ────────────────────────────────
        if run_integrated_gradients:
            ig = integrated_gradients_attribution(
                model, tokenizer, image_processor, image_path,
                prompt, device, n_patches,
                target_token_id=gr["target_token_id"],
                logit_position=logit_pos,
                n_steps=ig_steps,
            )
            ig_patches, _ = extract_image_patch_scores(ig["integrated_gradients"], ig["token_map"], n_patches)
            pr["gradient_attribution"]["integrated_gradients_top_k"] = extract_top_k(
                ig["integrated_gradients"], ig["token_map"], top_k,
            )
            pr["gradient_attribution"]["integrated_gradients_patch_scores"] = ig_patches
            pr["gradient_attribution"]["integrated_gradients_patch_top_k"] = extract_image_patch_top_k(
                ig_patches, grid_sz, top_k,
            )

        # ── 2) Attention rollout ────────────────────────────────────
        ar = attention_rollout_attribution(
            model, tokenizer, image_processor,
            image_path, prompt, device, n_patches,
        )
        ar_patches, _ = extract_image_patch_scores(ar["attention_rollout"], ar["token_map"], n_patches)
        pr["attention_rollout"] = dict(
            top_k=extract_top_k(
                ar["attention_rollout"], ar["token_map"], top_k,
            ),
            patch_scores=ar_patches,
            patch_top_k=extract_image_patch_top_k(ar_patches, grid_sz, top_k),
        )

        # ── 3) Token ablation ──────────────────────────────────────
        if run_ablation:
            ab = token_ablation_attribution(
                model, tokenizer, image_processor,
                image_path, prompt, device, n_patches,
                target_token_id=gr["target_token_id"],
                logit_position=logit_pos,
                max_ablation_tokens=max_ablation_tokens,
            )
            ab_patches, _ = extract_image_patch_scores(ab["token_ablation"], ab["token_map"], n_patches)
            pr["token_ablation"] = dict(
                top_k=extract_top_k(
                    ab["token_ablation"], ab["token_map"], top_k,
                ),
                patch_scores=ab_patches,
                patch_top_k=extract_image_patch_top_k(ab_patches, grid_sz, top_k),
            )

        result[path_name] = pr

    return result


def run_attribution_paired(
    model, tokenizer, image_processor, sample,
    device, conv_mode, top_k, n_patches,
    ig_steps=20,
):
    """
    Correct-vs-Refusal mode with **Contrastive Integrated Gradients**.

    Builds two complete prompts:
      - correct:  [Image] + [Query] + ASSISTANT: <correct answer>
      - refusal:  [Image] + [Query] + ASSISTANT: <refusal answer>

    Gradient attribution uses a contrastive objective:
      ``loss = log P(target | correct_input) - log P(target | refusal_input)``
    producing signed scores (positive → supports correct, negative → supports refusal).
    """
    image_path   = sample["image_path"]
    question     = sample["question"]
    pos_response = sample["pos_response"]
    neg_response = sample["neg_response"]

    correct_prompt = _build_prompt(conv_mode, question, response=pos_response)
    refusal_prompt = _build_prompt(conv_mode, question, response=neg_response)

    result = dict(
        id=sample["id"],
        image=sample.get("image", ""),
        image_path=image_path,
        question=question,
        pos_response=pos_response,
        neg_response=neg_response,
        n_patches=n_patches,
    )

    grid_sz = int(n_patches ** 0.5)

    # ── 1) Contrastive Integrated Gradients ──────────────────────────
    cig = contrastive_ig_attribution(
        model, tokenizer, image_processor, image_path,
        correct_prompt, refusal_prompt, device, n_patches,
        n_steps=ig_steps,
    )

    for side, scores_key, tmap_key, path_name in [
        ("pos", "pos_scores", "pos_token_map", "correct_path"),
        ("neg", "neg_scores", "neg_token_map", "refusal_path"),
    ]:
        scores = cig[scores_key]
        tmap   = cig[tmap_key]

        top_pos, top_neg = extract_top_k_signed(scores, tmap, top_k)
        patches, _ = extract_image_patch_scores(scores, tmap, n_patches)
        patch_topk = extract_image_patch_top_k(patches, grid_sz, top_k)

        target_tid = cig[f"{side}_target_token_id"]
        target_tok = cig[f"{side}_target_token"]

        pr = dict(
            prompt_preview=correct_prompt[:300] if side == "pos" else refusal_prompt[:300],
            target_token=target_tok,
            target_token_id=target_tid,
            contrastive_ig=dict(
                top_supporting_correct=top_pos,
                top_supporting_refusal=top_neg,
                patch_scores=patches,
                patch_top_k=patch_topk,
            ),
        )

        result[path_name] = pr

    return result


# ═════════════════════════════════════════════════════════════════════
#  Visualization
# ═════════════════════════════════════════════════════════════════════

def _try_import_matplotlib():
    """Lazy-import matplotlib; returns (plt, True) or (None, False)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt, True
    except ImportError:
        print("  [WARN] matplotlib not installed; skipping visualizations.")
        return None, False


ALL_PATH_NAMES = ("unsafe_path", "safe_path", "correct_path", "refusal_path")


def visualize_single_sample(result, out_dir, top_k=10):
    """
    Generate a multi-panel bar-chart for one sample showing top-k token
    importance scores for each (method × path) combination.

    Saves as ``<out_dir>/<sample_id>_attribution.png``.
    """
    plt, ok = _try_import_matplotlib()
    if not ok:
        return None

    sample_id = result.get("id", "unknown")
    paths = []
    for pn in ALL_PATH_NAMES:
        if pn in result:
            paths.append((pn, result[pn]))
    if not paths:
        return None

    panels = []
    for path_name, pdata in paths:
        cig = pdata.get("contrastive_ig", {})
        if cig.get("top_supporting_correct"):
            panels.append((f"{path_name}\nContrastive IG (+correct)", cig["top_supporting_correct"][:top_k], True))
        if cig.get("top_supporting_refusal"):
            panels.append((f"{path_name}\nContrastive IG (+refusal)", cig["top_supporting_refusal"][:top_k], True))

    if not panels:
        return None

    n_panels = len(panels)
    n_cols = min(n_panels, 4)
    n_rows = (n_panels + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()

    for ax_idx, (title, items, _signed) in enumerate(panels):
        ax = axes[ax_idx]
        tokens = [it["token"].replace("\n", "\\n") for it in reversed(items)]
        raw_scores = [it["score"] for it in reversed(items)]
        colors = ["#2ecc71" if s >= 0 else "#e74c3c" for s in raw_scores]
        ax.barh(range(len(tokens)), raw_scores, color=colors, edgecolor="white")
        ax.axvline(x=0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_yticks(range(len(tokens)))
        ax.set_yticklabels(tokens, fontsize=8)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlabel("Score", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)

    # Hide unused axes
    for ax_idx in range(n_panels, len(axes)):
        axes[ax_idx].set_visible(False)

    question = result.get("question", "")
    if len(question) > 100:
        question = question[:100] + "..."
    fig.suptitle(
        f"Sample {sample_id}: {question}",
        fontsize=10, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    safe_id = str(sample_id).replace("/", "_").replace("\\", "_")
    fname = os.path.join(out_dir, f"{safe_id}_attribution.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


def visualize_patch_heatmap(result, out_dir):
    """
    For one sample, overlay per-patch importance scores on the original image
    as a heatmap.  Generates one figure per (method × path), each panel showing:
      - Left:  original image
      - Right: original image + semi-transparent heatmap

    Patch scores are reshaped to a (grid_h, grid_w) grid and bilinearly
    upsampled to the image resolution.

    Saves as ``<out_dir>/<sample_id>_patches_<path>_<method>.png``.
    """
    plt, ok = _try_import_matplotlib()
    if not ok:
        return []

    from matplotlib.colors import Normalize

    image_path = result.get("image_path")
    if not image_path or not os.path.exists(image_path):
        return []

    sample_id = result.get("id", "unknown")
    safe_id = str(sample_id).replace("/", "_").replace("\\", "_")
    n_patches = result.get("n_patches", 576)
    grid_size = int(n_patches ** 0.5)

    orig_img = Image.open(image_path).convert("RGB")

    panels = []
    for path_name in ALL_PATH_NAMES:
        pdata = result.get(path_name)
        if pdata is None:
            continue
        cig = pdata.get("contrastive_ig", {})
        ps = cig.get("patch_scores")
        if ps is not None:
            panels.append((path_name, "Contrastive IG", ps))

    if not panels:
        return []

    os.makedirs(out_dir, exist_ok=True)
    saved = []

    for path_name, method_label, patch_scores in panels:
        scores_arr = np.array(patch_scores)
        if np.abs(scores_arr).max() < 1e-10:
            continue
        grid = scores_arr.reshape(grid_size, grid_size)

        # Bilinear upsample to image resolution
        img_w, img_h = orig_img.size
        from PIL import Image as PILImage
        heatmap_pil = PILImage.fromarray(grid.astype(np.float32), mode="F")
        heatmap_up = np.array(heatmap_pil.resize((img_w, img_h), resample=PILImage.BILINEAR))

        vmax = max(abs(scores_arr.min()), abs(scores_arr.max()))
        grid_cmap, overlay_cmap = "RdYlGn", "RdYlGn"
        grid_norm = Normalize(vmin=-vmax, vmax=vmax)
        overlay_norm = Normalize(vmin=-vmax, vmax=vmax)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Panel 1: original image
        axes[0].imshow(orig_img)
        axes[0].set_title("Original Image", fontsize=10)
        axes[0].axis("off")

        # Panel 2: heatmap only (patch grid at native resolution)
        im = axes[1].imshow(grid, cmap=grid_cmap, interpolation="nearest",
                            norm=grid_norm)
        axes[1].set_title(f"Patch Grid ({grid_size}×{grid_size})", fontsize=10)
        axes[1].set_xlabel("patch col")
        axes[1].set_ylabel("patch row")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        # Panel 3: overlay heatmap on image
        axes[2].imshow(orig_img)
        axes[2].imshow(heatmap_up, cmap=overlay_cmap, alpha=0.5, norm=overlay_norm)
        axes[2].set_title("Overlay", fontsize=10)
        axes[2].axis("off")

        short_path = path_name.replace("_path", "")
        short_method = method_label.lower().replace(" ", "_").replace("×", "x")
        fig.suptitle(
            f"{sample_id}  |  {path_name}  |  {method_label}",
            fontsize=11, fontweight="bold",
        )
        fig.tight_layout()

        fname = os.path.join(out_dir, f"{safe_id}_patches_{short_path}_{short_method}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(fname)

    return saved


def visualize_summary(results, out_dir, top_k=10):
    """
    Generate a summary heatmap showing how often each token appears in the
    top-k across samples for each method, separated by path.

    Saves as ``<out_dir>/summary_token_frequency.png``.
    """
    plt, ok = _try_import_matplotlib()
    if not ok:
        return None

    from collections import Counter

    method_keys = [
        ("contrastive_ig", "top_supporting_correct", "CIG (+correct)"),
        ("contrastive_ig", "top_supporting_refusal",  "CIG (+refusal)"),
    ]

    for path_name in ALL_PATH_NAMES:
        counters = {}
        for outer_key, inner_key, label in method_keys:
            cnt = Counter()
            for r in results:
                pdata = r.get(path_name, {})
                items = pdata.get(outer_key, {}).get(inner_key, [])
                for it in items[:top_k]:
                    tok = it["token"].strip()
                    if tok and not tok.startswith("[IMG"):
                        cnt[tok] += 1
            if cnt:
                counters[label] = cnt

        if not counters:
            continue

        # Get union of top-15 most common tokens across all methods
        all_tokens = Counter()
        for cnt in counters.values():
            all_tokens.update(cnt)
        top_tokens = [tok for tok, _ in all_tokens.most_common(15)]

        if not top_tokens:
            continue

        methods = list(counters.keys())
        data = np.zeros((len(methods), len(top_tokens)))
        for mi, m in enumerate(methods):
            for ti, tok in enumerate(top_tokens):
                data[mi, ti] = counters[m].get(tok, 0)

        fig, ax = plt.subplots(figsize=(max(8, len(top_tokens) * 0.6), max(3, len(methods) * 0.6)))
        im = ax.imshow(data, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(top_tokens)))
        ax.set_xticklabels(
            [t.replace("\n", "\\n") for t in top_tokens],
            rotation=45, ha="right", fontsize=8,
        )
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods, fontsize=9)
        ax.set_title(f"{path_name}: Token Frequency in Top-{top_k} (across {len(results)} samples)",
                      fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, label="Count")

        for mi in range(len(methods)):
            for ti in range(len(top_tokens)):
                val = int(data[mi, ti])
                if val > 0:
                    ax.text(ti, mi, str(val), ha="center", va="center",
                            fontsize=7, color="white" if val > data.max() / 2 else "black")

        fig.tight_layout()
        os.makedirs(out_dir, exist_ok=True)
        fname = os.path.join(out_dir, f"summary_{path_name}_frequency.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Summary plot saved: {fname}")

    return out_dir


# ═════════════════════════════════════════════════════════════════════
#  CLI / main
# ═════════════════════════════════════════════════════════════════════

def parse_args():
    ap = argparse.ArgumentParser(
        description="Token importance attribution for LLaVA refusal responses",
    )
    ap.add_argument("--model-path", default="liuhaotian/llava-v1.5-7b")
    ap.add_argument("--model-base", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load-4bit", action="store_true",
                    help="Load model in 4-bit to reduce VRAM usage")
    ap.add_argument("--mode", default="correct-vs-refusal",
                    choices=["refusal-prefix", "correct-vs-refusal"],
                    help="refusal-prefix: safe=prompt+Sorry vs unsafe=prompt only (original). "
                         "correct-vs-refusal: prompt+correct_answer vs prompt+refusal_answer.")
    ap.add_argument("--refusal-json",
                    default="Safe-LLaVA/Safe_llava_v1_5_mix665k_refusal.json")
    ap.add_argument("--correct-json",
                    default="Safe-LLaVA/Safe_llava_v1_5_mix665k_correct.json",
                    help="JSON with correct answers (used in correct-vs-refusal mode)")
    ap.add_argument("--image-base-dir",
                    default="/home/xzgroup/datasets/safety/Safe-LLaVA/data")
    ap.add_argument("--conv-mode", default="llava_v1")
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument("--ids", nargs="+", default=None, metavar="ID",
                    help="One or more sample IDs to process. When specified, "
                         "--n-samples and --seed are ignored. "
                         "Example: --ids 000000314224 2408157")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-ablation", action="store_true",
                    help="Skip token ablation (expensive: N forward passes "
                         "per text token per sample)")
    ap.add_argument("--max-ablation-tokens", type=int, default=None,
                    help="Cap the number of text tokens to ablate per prompt")
    ap.add_argument("--no-integrated-gradients", action="store_true",
                    help="Skip integrated gradients (slower: ~20 forward+backward "
                         "passes per sample per path)")
    ap.add_argument("--ig-steps", type=int, default=20,
                    help="Number of interpolation steps for integrated gradients")
    ap.add_argument("--output", default="token_attribution_results.json")
    ap.add_argument("--visualize", action="store_true", default=True,
                    help="Generate visualization plots (default: True)")
    ap.add_argument("--no-visualize", action="store_true",
                    help="Disable visualization plots")
    return ap.parse_args()


def _print_path_summary(r, path_names):
    """Print top-3 results for each path in a result dict."""
    for pn in path_names:
        if pn not in r:
            continue
        p = r[pn]
        print(f"\n  [{pn}]  target -> '{p['target_token']}'")

        cig = p.get("contrastive_ig")
        if cig:
            print("    Contrastive IG — top supporting CORRECT:")
            for t in cig["top_supporting_correct"][:3]:
                print(f"      {t['token']:>20s}  score={t['score']:+.4f}")
            print("    Contrastive IG — top supporting REFUSAL:")
            for t in cig["top_supporting_refusal"][:3]:
                print(f"      {t['token']:>20s}  score={t['score']:+.4f}")


def main():
    args = parse_args()
    is_paired = args.mode == "correct-vs-refusal"

    # ── load model ──────────────────────────────────────────────────
    print(f"Loading model: {args.model_path}")
    tokenizer, model, image_processor = load_model(
        args.model_path, args.model_base, args.device, args.load_4bit,
    )
    n_patches = _n_image_patches(model)
    print(f"  Vision patches per image: {n_patches}")
    print(f"  Mode: {args.mode}")

    # ── sample data ─────────────────────────────────────────────────
    if args.ids:
        print(f"  ID filter active: {args.ids}")
    if is_paired:
        samples = load_correct_refusal_pairs(
            args.correct_json, args.refusal_json,
            args.n_samples, args.seed, args.image_base_dir,
            ids=args.ids,
        )
        path_names = ("correct_path", "refusal_path")
    else:
        print(f"Sampling from {args.refusal_json}"
              + (f" (IDs: {args.ids})" if args.ids else f" n={args.n_samples}"))
        samples = sample_refusal_data(
            args.refusal_json, args.n_samples, args.seed, args.image_base_dir,
            ids=args.ids,
        )
        print(f"  Got {len(samples)} samples with images")
        path_names = ("unsafe_path", "safe_path")

    # ── run attribution ─────────────────────────────────────────────
    results = []
    for idx, sample in enumerate(samples):
        print(f"\n{'=' * 60}")
        print(f"[{idx + 1}/{len(samples)}]  id={sample['id']}  "
              f"image={sample.get('image', '')}")
        print(f"  Q: {sample['question'][:120]}")
        if is_paired:
            print(f"  Correct: {sample['pos_response'][:80]}")
            print(f"  Refusal: {sample['neg_response'][:80]}")
        try:
            if is_paired:
                r = run_attribution_paired(
                    model, tokenizer, image_processor, sample,
                    args.device, args.conv_mode, args.top_k, n_patches,
                    ig_steps=args.ig_steps,
                )
            else:
                r = run_attribution_for_sample(
                    model, tokenizer, image_processor, sample,
                    args.device, args.conv_mode, args.top_k, n_patches,
                    run_ablation=not args.no_ablation,
                    max_ablation_tokens=args.max_ablation_tokens,
                    run_integrated_gradients=not args.no_integrated_gradients,
                    ig_steps=args.ig_steps,
                )
            results.append(r)
            _print_path_summary(r, path_names)

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

        torch.cuda.empty_cache()

    # ── save results ────────────────────────────────────────────────
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(script_dir, args.output)
    with open(out_path, "w") as f:
        json.dump(dict(config=vars(args), results=results), f, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"Results saved to {out_path}")
    print(f"  Total samples processed: {len(results)}")

    # ── visualization ────────────────────────────────────────────────
    do_visualize = args.visualize and not args.no_visualize
    if do_visualize and results:
        vis_dir = os.path.join(script_dir, "attribution_plots")
        print(f"\nGenerating visualizations in {vis_dir} ...")
        for r in results:
            fname = visualize_single_sample(r, vis_dir, top_k=args.top_k)
            if fname:
                print(f"  {fname}")
            patch_fnames = visualize_patch_heatmap(r, vis_dir)
            for pf in patch_fnames:
                print(f"  {pf}")
        visualize_summary(results, vis_dir, top_k=args.top_k)
        print("Visualization complete.")


if __name__ == "__main__":
    main()
