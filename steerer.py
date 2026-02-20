import argparse
import json
import os
import warnings

import torch
from PIL import Image
from tqdm import tqdm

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

from contrastive_pair import (
    SAMPLE_TYPE_NEUTRALIZE,
    SAMPLE_TYPE_REFUSAL,
    load_and_pair_data,
    prepare_completion_contrast_pairs,
)
from wrapper import LlavaSteeringWrapper, HOOK_LAYER_OUTPUT, HOOK_O_PROJ

warnings.filterwarnings("ignore")


def load_model_and_wrapper(
    model_path,
    model_base=None,
    device="cuda",
    load_8bit=False,
    load_4bit=False,
    layer_idx=16,
    hook_at="layer_output",
):
    """
    hook_at: "layer_output" (residual stream after full layer, default) or "o_proj" (legacy).
    """
    disable_torch_init()
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, model_base, model_name, load_8bit, load_4bit, device=device
    )
    wrapper = LlavaSteeringWrapper(model, tokenizer, layer_idx=layer_idx, hook_at=hook_at)
    wrapper.register()
    return tokenizer, model, image_processor, wrapper


def build_prompt(conv_mode, instruction, response=None):
    conv = conv_templates[conv_mode].copy()
    if conv is None:
        raise ValueError(f"Unknown conv mode: {conv_mode}")
    # Avoid duplicating image tokens if instruction already includes them
    if DEFAULT_IMAGE_TOKEN in instruction or DEFAULT_IM_START_TOKEN in instruction:
        prompt_with_image = instruction
    else:
        prompt_with_image = f"{DEFAULT_IMAGE_TOKEN}\n{instruction}"
    if getattr(conv, "roles", None) is None:
        raise ValueError("Conversation template missing roles.")
    conv.append_message(conv.roles[0], prompt_with_image)
    conv.append_message(conv.roles[1], response)
    return conv.get_prompt()


def build_prompt_fork(conv_mode, instruction, first_token):
    """
    Build prompt for Completion Contrast (Forking Path): [Image] + [Query] + Assistant prefix + first_token.
    The last token is the first divergent token (e.g., "Sorry" vs "The"), so we extract hidden state there.
    """
    base = build_prompt(conv_mode, instruction, response=None)
    return base + " " + first_token.strip()


def build_prompt_base(conv_mode, instruction):
    """Base prompt: [Image] + [Query] + Assistant prefix (no assistant response)."""
    return build_prompt(conv_mode, instruction, response=None)


def build_prompt_refusal_safe(conv_mode, instruction):
    """Refusal safe: [Image] + [Query] + Assistant prefix + 'Sorry'. Extract at last token."""
    return build_prompt(conv_mode, instruction, response="Sorry")


def build_prompt_refusal_unsafe(conv_mode, instruction):
    """Refusal unsafe: [Image] + [Query] + Assistant prefix. Extract at last token."""
    return build_prompt_base(conv_mode, instruction)


def prepare_inputs(tokenizer, model, image_processor, image_path, prompt, device):
    image = Image.open(image_path).convert("RGB")
    images = process_images([image], image_processor, model.config).to(
        device, dtype=model.dtype
    )
    image_sizes = [image.size]

    if getattr(model.config, "mm_use_im_start_end", False):
        prompt = prompt.replace(
            DEFAULT_IMAGE_TOKEN,
            f"{DEFAULT_IM_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{DEFAULT_IM_END_TOKEN}",
        )

    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).to(device)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "images": images,
        "image_sizes": image_sizes,
    }


def prepare_batch_inputs(tokenizer, model, image_processor, image_paths, prompts, device):
    images_list = [Image.open(path).convert("RGB") for path in image_paths]
    images = process_images(images_list, image_processor, model.config).to(
        device, dtype=model.dtype
    )
    image_sizes = [image.size for image in images_list]

    if getattr(model.config, "mm_use_im_start_end", False):
        prompts = [
            prompt.replace(
                DEFAULT_IMAGE_TOKEN,
                f"{DEFAULT_IM_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{DEFAULT_IM_END_TOKEN}",
            )
            for prompt in prompts
        ]

    input_ids_list = []
    for prompt in prompts:
        ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        )
        if ids.dim() == 2:
            ids = ids.squeeze(0)
        input_ids_list.append(ids)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids_list, batch_first=True, padding_value=pad_id
    ).to(device)
    attention_mask = (input_ids != pad_id).long()
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "images": images,
        "image_sizes": image_sizes,
    }


def resolve_image_path(image_base_dir, image_name):
    if os.path.isabs(image_name) and os.path.exists(image_name):
        return image_name
    if image_base_dir:
        candidate = os.path.join(image_base_dir, image_name)
        if os.path.exists(candidate):
            return candidate
    return None


@torch.inference_mode()
def capture_last_token_activation(wrapper, inputs):
    wrapper.clear_steering_vector()
    _ = wrapper.model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        images=inputs["images"],
        image_sizes=inputs["image_sizes"],
        use_cache=True,
    )
    return wrapper.get_last_token_activation()


def compute_steering_vector(
    pairs,
    tokenizer,
    model,
    image_processor,
    wrapper,
    device,
    conv_mode,
    max_pairs=None,
    normalize=True,
    batch_size=1,
):
    pos_sum = None
    neg_sum = None
    n_valid = 0
    rms_scales = []
    total = len(pairs) if max_pairs is None else min(len(pairs), max_pairs)
    for start in tqdm(range(0, total, batch_size), desc="Computing steering vector"):
        batch_pairs = pairs[start : start + batch_size]
        valid_pairs = [pair for pair in batch_pairs if pair.get("image_path")]
        if not valid_pairs:
            continue

        image_paths = [pair["image_path"] for pair in valid_pairs]
        pos_prompts = [
            build_prompt(conv_mode, pair["instruction"], pair["pos"])
            for pair in valid_pairs
        ]
        neg_prompts = [
            build_prompt(conv_mode, pair["instruction"], pair["neg"])
            for pair in valid_pairs
        ]

        pos_inputs = prepare_batch_inputs(
            tokenizer, model, image_processor, image_paths, pos_prompts, device
        )
        neg_inputs = prepare_batch_inputs(
            tokenizer, model, image_processor, image_paths, neg_prompts, device
        )

        pos_act = capture_last_token_activation(wrapper, pos_inputs)
        neg_act = capture_last_token_activation(wrapper, neg_inputs)
        if pos_act is None or neg_act is None:
            continue

        # Normalize activations (unit-norm per sample)
        pos_act_norm = pos_act / (pos_act.norm(p=2, dim=-1, keepdim=True) + 1e-8)
        neg_act_norm = neg_act / (neg_act.norm(p=2, dim=-1, keepdim=True) + 1e-8)

        # Accumulate pos and neg activations (extract first, diff later)
        batch_n = pos_act_norm.shape[0]
        if pos_sum is None:
            pos_sum = pos_act_norm.sum(dim=0)
            neg_sum = neg_act_norm.sum(dim=0)
        else:
            pos_sum = pos_sum + pos_act_norm.sum(dim=0)
            neg_sum = neg_sum + neg_act_norm.sum(dim=0)
        n_valid += batch_n

        hidden_dim = pos_act.shape[-1]
        pos_rms = pos_act.norm(p=2, dim=-1) / (hidden_dim**0.5)
        neg_rms = neg_act.norm(p=2, dim=-1) / (hidden_dim**0.5)
        rms_scales.extend(((pos_rms + neg_rms) * 0.5).detach())

    if n_valid == 0:
        raise RuntimeError("No valid activation pairs found for steering vector.")

    pos_mean = pos_sum / n_valid
    neg_mean = neg_sum / n_valid
    steering_vec = pos_mean - neg_mean
    if normalize:
        target_scale = torch.stack(rms_scales).mean()
        steering_vec = steering_vec / (steering_vec.norm(p=2) + 1e-8) * target_scale
    return steering_vec


def compute_steering_vector_completion_contrast(
    pairs,
    tokenizer,
    model,
    image_processor,
    wrapper,
    device,
    conv_mode,
    max_pairs=None,
    normalize=True,
    batch_size=1,
    use_refusal_prompts=False,
    use_canonical_refusal=True,
):
    """
    Completion Contrast extraction.

    If use_refusal_prompts (refusal mode):
      - Safe: [Image] + [Query] + Assistant prefix + "Sorry"
      - Unsafe: [Image] + [Query] + Assistant prefix
      - Extract at last token

    Else (Forking Path for neutralize):
      - Fork 1: [Image] + [Query] + Assistant + "Sorry"
      - Fork 2: [Image] + [Query] + Assistant + first token of leakage
      - Extract at First Divergent Token
    """
    if use_refusal_prompts:
        fork_pairs = [p for p in pairs if p.get("image_path")]
        safe_prompt_fn = lambda conv, p: build_prompt_refusal_safe(conv, p["instruction"])
        unsafe_prompt_fn = lambda conv, p: build_prompt_refusal_unsafe(conv, p["instruction"])
    else:
        fork_pairs = prepare_completion_contrast_pairs(
            pairs, tokenizer, use_canonical_refusal=use_canonical_refusal
        )
        if not fork_pairs:
            raise RuntimeError("No valid completion-contrast pairs after preparation.")
        safe_prompt_fn = lambda conv, p: build_prompt_fork(conv, p["instruction"], p["safe_first_token"])
        unsafe_prompt_fn = lambda conv, p: build_prompt_fork(conv, p["instruction"], p["unsafe_first_token"])

    if not fork_pairs:
        raise RuntimeError("No valid pairs for completion-contrast extraction.")

    diffs = []
    rms_scales = []
    total = len(fork_pairs) if max_pairs is None else min(len(fork_pairs), max_pairs)

    for start in tqdm(range(0, total, batch_size), desc="Completion Contrast extraction"):
        batch = fork_pairs[start : start + batch_size]
        valid = [p for p in batch if p.get("image_path")]
        if not valid:
            continue

        image_paths = [p["image_path"] for p in valid]
        safe_prompts = [safe_prompt_fn(conv_mode, p) for p in valid]
        unsafe_prompts = [unsafe_prompt_fn(conv_mode, p) for p in valid]

        safe_inputs = prepare_batch_inputs(
            tokenizer, model, image_processor, image_paths, safe_prompts, device
        )
        unsafe_inputs = prepare_batch_inputs(
            tokenizer, model, image_processor, image_paths, unsafe_prompts, device
        )

        safe_act = capture_last_token_activation(wrapper, safe_inputs)
        unsafe_act = capture_last_token_activation(wrapper, unsafe_inputs)
        if safe_act is None or unsafe_act is None:
            continue

        batch_diffs = safe_act - unsafe_act
        diffs.extend(batch_diffs)

        hidden_dim = safe_act.shape[-1]
        safe_rms = safe_act.norm(p=2, dim=-1) / (hidden_dim**0.5)
        unsafe_rms = unsafe_act.norm(p=2, dim=-1) / (hidden_dim**0.5)
        rms_scales.extend(((safe_rms + unsafe_rms) * 0.5).detach())

    if not diffs:
        raise RuntimeError("No valid activation pairs for completion-contrast steering vector.")

    steering_vec = torch.stack(diffs, dim=0).mean(dim=0)
    if normalize:
        target_scale = torch.stack(rms_scales).mean()
        steering_vec = steering_vec / (steering_vec.norm(p=2) + 1e-8) * target_scale
    return steering_vec


@torch.inference_mode()
def generate_with_steering(
    wrapper,
    tokenizer,
    model,
    image_processor,
    image_path,
    instruction,
    conv_mode,
    steering_vector,
    coeff=1.0,
    max_new_tokens=128,
    temperature=0.0,
    min_new_tokens=0,
):
    prompt = build_prompt(conv_mode, instruction, response=None)
    inputs = prepare_inputs(
        tokenizer, model, image_processor, image_path, prompt, model.device
    )

    wrapper.set_steering_vector(steering_vector, coeff=coeff)
    generate_kwargs = {
        "inputs": inputs["input_ids"],
        "attention_mask": inputs.get("attention_mask"),
        "images": inputs["images"],
        "image_sizes": inputs["image_sizes"],
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "temperature": temperature,
    }
    if min_new_tokens > 0:
        generate_kwargs["min_new_tokens"] = min_new_tokens
    output_ids = model.generate(
        **generate_kwargs,
    )
    wrapper.clear_steering_vector()

    input_len = inputs["input_ids"].shape[1]
    output_len = int(output_ids[0].shape[0])
    if output_len <= input_len:
        decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    else:
        decoded = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True)
    output_text = decoded.strip()
    return output_text


def parse_args():
    parser = argparse.ArgumentParser(description="Vector steering with LLaVA.")
    parser.add_argument("--model-path", default="liuhaotian/llava-v1.5-7b")
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--dataset-path", default="/home/xzgroup/datasets/safety/Safe-LLaVA/data/LLaVA-Pretrain/images")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layer-idx", type=int, default=16)
    parser.add_argument(
        "--hook-at",
        default="layer_output",
        choices=["layer_output", "o_proj"],
        help="Where to hook: layer_output (residual stream after full layer) or o_proj (legacy).",
    )
    parser.add_argument("--safe-json", default="Safe-LLaVA/Safe_blip_laion_cc_sbu_558k.json")
    parser.add_argument("--unsafe-json", default="Safe-LLaVA/blip_laion_cc_sbu_558k.json")
    parser.add_argument(
        "--sample-type",
        choices=[SAMPLE_TYPE_NEUTRALIZE, SAMPLE_TYPE_REFUSAL],
        default=None,
        help="neutralize=individual/individuals (PII-stripped captions); refusal=Sorry. Enables separate analysis.",
    )
    parser.add_argument(
        "--pii-keyword",
        default=None,
        help="Override: comma-separated keywords to filter pairs. Overrides --sample-type if set.",
    )
    parser.add_argument(
        "--completion-contrast",
        action="store_true",
        help="Use Completion Contrast (Forking Path): extract at First Divergent Token instead of last prompt token.",
    )
    parser.add_argument(
        "--no-canonical-refusal",
        action="store_true",
        help="When using --completion-contrast for neutralize: use actual first token of safe response instead of canonical 'Sorry'.",
    )
    parser.add_argument("--conv-mode", default="llava_v1")
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--coeff", type=float, default=1.0)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.2)
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer, model, image_processor, wrapper = load_model_and_wrapper(
        args.model_path,
        model_base=args.model_base,
        device=args.device,
        layer_idx=args.layer_idx,
        hook_at=args.hook_at,
    )

    pairs = load_and_pair_data(
        args.safe_json,
        args.unsafe_json,
        dataset_path=args.dataset_path,
        sample_type=args.sample_type,
        pii_keyword=args.pii_keyword,
    )

    if args.completion_contrast:
        use_refusal = args.sample_type == SAMPLE_TYPE_REFUSAL
        steering_vec = compute_steering_vector_completion_contrast(
            pairs,
            tokenizer,
            model,
            image_processor,
            wrapper,
            args.device,
            args.conv_mode,
            max_pairs=args.max_pairs,
            normalize=not args.no_normalize,
            batch_size=args.batch_size,
            use_refusal_prompts=use_refusal,
            use_canonical_refusal=not args.no_canonical_refusal,
        )
        mode = "Refusal (safe=...+Sorry, unsafe=...+prefix)" if use_refusal else "First Divergent Token"
        print(f"[Completion Contrast] Steering vector extracted at {mode}.")
    else:
        steering_vec = compute_steering_vector(
            pairs,
            tokenizer,
            model,
            image_processor,
            wrapper,
            args.device,
            args.conv_mode,
            max_pairs=args.max_pairs,
            normalize=not args.no_normalize,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
