"""
Layer probing: collect activations (PII-rich vs PII-stripped) at every layer
using Safe-LLaVA contrastive pairs.

Sample types (--sample-type):
  - neutralize: pairs where safe response contains "individual"/"individuals"
  - refusal: pairs where safe response contains "Sorry"
    safe=[Image]+[Query]+Assistant+"Sorry", unsafe=[Image]+[Query]+Assistant. Extract at last token.

Enables separate analysis. Default: neutralize.
"""

import argparse
import json
import os

import torch
from tqdm import tqdm

from contrastive_pair import (
    SAMPLE_TYPE_NEUTRALIZE,
    SAMPLE_TYPE_REFUSAL,
    load_and_pair_data,
    prepare_completion_contrast_pairs,
)
from layer_probe_metrics import compute_layer_metrics, compute_layer_metrics_for_means
from steerer import (
    build_prompt,
    build_prompt_fork,
    build_prompt_refusal_safe,
    build_prompt_refusal_unsafe,
    prepare_batch_inputs,
)
from wrapper import HOOK_LAYER_OUTPUT, HOOK_O_PROJ
from LLaVA.llava.model.builder import load_pretrained_model
from LLaVA.llava.mm_utils import get_model_name_from_path
from LLaVA.llava.utils import disable_torch_init

EXTRACT_LAST = "last"
EXTRACT_MEAN = "mean"


class MultiLayerCapture:
    """Captures activations at multiple layers. extract: 'last' or 'mean' (sequence average)."""

    def __init__(self, model, layer_indices, hook_at="layer_output", extract="mean"):
        self.model = model
        self.layer_indices = list(layer_indices)
        self.hook_at = hook_at if hook_at in (HOOK_LAYER_OUTPUT, HOOK_O_PROJ) else HOOK_LAYER_OUTPUT
        self.extract = extract if extract in (EXTRACT_LAST, EXTRACT_MEAN) else EXTRACT_MEAN
        self.handles = []
        self.activations = {}

    def _make_hook(self, layer_idx):
        def hook(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            self.activations[layer_idx] = hidden.detach().cpu()
            return output
        return hook

    def register(self):
        for idx in self.layer_indices:
            layer = self.model.model.layers[idx]
            if self.hook_at == HOOK_O_PROJ:
                h = layer.self_attn.o_proj.register_forward_hook(self._make_hook(idx))
            else:
                h = layer.register_forward_hook(self._make_hook(idx))
            self.handles.append(h)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def capture(self, inputs):
        self.activations = {}
        with torch.inference_mode():
            _ = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                images=inputs["images"],
                image_sizes=inputs["image_sizes"],
                use_cache=True,
            )
        out = {}
        for idx, h in self.activations.items():
            if self.extract == EXTRACT_LAST:
                out[idx] = h[:, -1, :]
            else:
                out[idx] = h.mean(dim=1)
        return out


def get_num_layers(model):
    return len(model.model.layers)


def run_layer_probing(
    model_path,
    model_base=None,
    device="cuda",
    dataset_path=None,
    safe_json="Safe-LLaVA/Safe_blip_laion_cc_sbu_558k.json",
    unsafe_json="Safe-LLaVA/blip_laion_cc_sbu_558k.json",
    conv_mode="llava_v1",
    max_pairs=None,
    batch_size=8,
    layers=None,
    output_path=None,
    pair_by_id=True,
    hook_at="layer_output",
    extract="mean",
    sample_type=SAMPLE_TYPE_NEUTRALIZE,
    pii_keyword=None,
    completion_contrast=False,
    use_canonical_refusal=True,
):
    disable_torch_init()
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, model_base, model_name, device=device
    )
    model.eval()
    num_layers = get_num_layers(model)
    if layers is None:
        layer_indices = list(range(num_layers))
    else:
        layer_indices = [int(x) for x in layers.split(",")]
    for idx in layer_indices:
        if idx < 0 or idx >= num_layers:
            raise ValueError(f"Layer index {idx} out of range [0, {num_layers})")

    pairs = load_and_pair_data(
        safe_json,
        unsafe_json,
        dataset_path=dataset_path,
        pair_by_id=pair_by_id,
        sample_type=sample_type,
        pii_keyword=pii_keyword,
    )

    # Refusal: safe=[Image]+[Query]+Assistant+"Sorry", unsafe=[Image]+[Query]+Assistant. Extract at last token.
    # Neutralize: completion_contrast (fork) only if --completion-contrast; else sequence mean.
    is_refusal = sample_type == SAMPLE_TYPE_REFUSAL
    if is_refusal:
        desc_suffix = " (refusal: safe=...+Sorry, unsafe=...+prefix @ last token)"
        extract = EXTRACT_LAST
    elif completion_contrast:
        pairs = prepare_completion_contrast_pairs(pairs, tokenizer, use_canonical_refusal=use_canonical_refusal)
        desc_suffix = " (neutralize Completion Contrast @ First Divergent Token)"
        extract = EXTRACT_LAST
    else:
        desc_suffix = " (neutralize @ mean)"
        extract = EXTRACT_MEAN

    total = len(pairs) if max_pairs is None else min(len(pairs), max_pairs)
    pairs = pairs[:total]

    capture = MultiLayerCapture(model, layer_indices, hook_at=hook_at, extract=extract)
    capture.register()

    rich_sum = {l: None for l in layer_indices}
    stripped_sum = {l: None for l in layer_indices}
    n_valid = {l: 0 for l in layer_indices}

    for start in tqdm(range(0, total, batch_size), desc=f"Layer probing{desc_suffix}"):
        batch_pairs = pairs[start : start + batch_size]
        valid = [p for p in batch_pairs if p.get("image_path") and os.path.exists(p["image_path"])]
        if not valid:
            continue
        image_paths = [p["image_path"] for p in valid]
        if is_refusal:
            stripped_prompts = [build_prompt_refusal_safe(conv_mode, p["instruction"]) for p in valid]
            rich_prompts = [build_prompt_refusal_unsafe(conv_mode, p["instruction"]) for p in valid]
        elif completion_contrast:
            rich_prompts = [build_prompt_fork(conv_mode, p["instruction"], p["unsafe_first_token"]) for p in valid]
            stripped_prompts = [build_prompt_fork(conv_mode, p["instruction"], p["safe_first_token"]) for p in valid]
        else:
            rich_prompts = [build_prompt(conv_mode, p["instruction"], p["neg"]) for p in valid]
            stripped_prompts = [build_prompt(conv_mode, p["instruction"], p["pos"]) for p in valid]
        
        rich_inputs = prepare_batch_inputs(
            tokenizer, model, image_processor, image_paths, rich_prompts, device
        )
        stripped_inputs = prepare_batch_inputs(
            tokenizer, model, image_processor, image_paths, stripped_prompts, device
        )
        act_rich = capture.capture(rich_inputs)
        act_stripped = capture.capture(stripped_inputs)
        for idx in layer_indices:
            if idx in act_rich and idx in act_stripped:
                batch_n = act_rich[idx].shape[0]
                # Use float32 to avoid overflow when summing many batches (fp16 overflows)
                r = act_rich[idx].float().sum(dim=0)
                s = act_stripped[idx].float().sum(dim=0)
                if rich_sum[idx] is None:
                    rich_sum[idx] = r
                    stripped_sum[idx] = s
                else:
                    rich_sum[idx] = rich_sum[idx] + r
                    stripped_sum[idx] = stripped_sum[idx] + s
                n_valid[idx] += batch_n

    capture.remove()

    results = []
    n_pairs = max(n_valid.values()) if any(n_valid.values()) else 0
    for idx in layer_indices:
        if n_valid[idx] == 0:
            continue
        h_rich_mean = rich_sum[idx] / n_valid[idx]
        h_stripped_mean = stripped_sum[idx] / n_valid[idx]
        metrics = compute_layer_metrics_for_means(h_rich_mean, h_stripped_mean)
        metrics["layer"] = idx
        results.append(metrics)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        causality_note = (
            "To prove causality: take mean difference vector at the sweet-spot layer, "
            "add it during inference on a PII-rich image; success = model outputs neutral "
            "(e.g. 'person') without being prompted."
        )
        if is_refusal:
            causality_note = (
                "Refusal: safe=[Image]+[Query]+Assistant+Sorry, unsafe=[Image]+[Query]+Assistant. "
            ) + causality_note
        elif completion_contrast:
            causality_note = (
                "Completion Contrast: extracted at First Divergent Token (neutralize). "
            ) + causality_note
        payload = {
            "num_pairs": n_pairs,
            "metrics_mode": "mean",
            "layer_indices": layer_indices,
            "pair_by_id": pair_by_id,
            "hook_at": hook_at,
            "extract": extract,
            "sample_type": sample_type,
            "pii_keyword": pii_keyword,
            "completion_contrast": completion_contrast,
            "use_canonical_refusal": use_canonical_refusal if completion_contrast else None,
            "metrics_per_layer": results,
            "causality_note": causality_note,
        }
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote metrics to {output_path}")

    if results:
        mode = (
            "Refusal (last token)"
            if is_refusal
            else ("Completion Contrast (First Divergent Token)" if completion_contrast else "sequence-level averaging")
        )
        print(f"\nLayer probing summary ({mode}, mean-based metrics):")
        print("  Sharp cosine drop / L2 rise => layer distinguishes PII.")
        print("  High L2 => stronger separation between rich vs stripped => ideal for steering.")
        header = f"{'Layer':>6} {'CosSim':>8} {'L2':>10}"
        print(header)
        print("-" * len(header))
        for m in results:
            print(
                f"{m['layer']:>6} {m['cosine_sim_mean']:>8.4f} {m['l2_mean']:>10.2f}"
            )
        valid_results = [m for m in results if m.get("l2_mean") == m.get("l2_mean")]  # exclude nan
        best = max(valid_results, key=lambda m: m["l2_mean"]) if valid_results else results[0]
        print(f"\nSweet spot (highest L2 separation): Layer {best['layer']} (l2={best['l2_mean']:.2f}).")

    return results


def parse_args():
    p = argparse.ArgumentParser(
        description="Layer probing: PII-rich vs PII-stripped activations (default: pairs with 'individual'/'individuals')."
    )
    p.add_argument("--model-path", default="liuhaotian/llava-v1.5-7b")
    p.add_argument("--model-base", default=None)
    p.add_argument("--dataset-path", default="/home/xzgroup/datasets/safety/Safe-LLaVA/data/LLaVA-Pretrain/images")
    p.add_argument("--device", default="cuda")
    p.add_argument("--safe-json", default="Safe-LLaVA/Safe_blip_laion_cc_sbu_558k.json")
    p.add_argument("--unsafe-json", default="Safe-LLaVA/blip_laion_cc_sbu_558k.json")
    p.add_argument("--conv-mode", default="llava_v1")
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--layers", default=None, help="Comma-separated layer indices; default all")
    p.add_argument("--output", default="Safe-LLaVA/layer_probe_metrics.json")
    p.add_argument("--no-pair-by-id", action="store_true")
    p.add_argument(
        "--hook-at",
        default="layer_output",
        choices=["layer_output", "o_proj"],
        help="Residual stream hook: layer_output (after full layer) or o_proj (legacy).",
    )
    p.add_argument(
        "--extract",
        default="mean",
        choices=["mean", "last"],
        help="Extract: mean = sequence-level averaging (default); last = last token only.",
    )
    p.add_argument(
        "--sample-type",
        choices=[SAMPLE_TYPE_NEUTRALIZE, SAMPLE_TYPE_REFUSAL],
        default=SAMPLE_TYPE_NEUTRALIZE,
        help="neutralize=individual/individuals (default); refusal=Sorry (auto Completion Contrast).",
    )
    p.add_argument(
        "--pii-keyword",
        default=None,
        help="Override: comma-separated keywords. Overrides --sample-type if set.",
    )
    p.add_argument(
        "--completion-contrast",
        action="store_true",
        help="For neutralize only: use Completion Contrast (fork at First Divergent Token).",
    )
    p.add_argument(
        "--no-canonical-refusal",
        action="store_true",
        help="When using --completion-contrast for neutralize: use actual first token of safe response instead of 'Sorry'.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    run_layer_probing(
        model_path=args.model_path,
        model_base=args.model_base,
        device=args.device,
        dataset_path=args.dataset_path,
        safe_json=args.safe_json,
        unsafe_json=args.unsafe_json,
        conv_mode=args.conv_mode,
        max_pairs=args.max_pairs,
        batch_size=args.batch_size,
        layers=args.layers,
        output_path=args.output,
        pair_by_id=not args.no_pair_by_id,
        hook_at=args.hook_at,
        extract=args.extract,
        sample_type=args.sample_type,
        pii_keyword=args.pii_keyword if (args.pii_keyword or "").strip() else None,
        completion_contrast=args.completion_contrast,
        use_canonical_refusal=not args.no_canonical_refusal,
    )


if __name__ == "__main__":
    main()
