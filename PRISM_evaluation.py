import argparse
import json
import os
import uuid

from tqdm import tqdm

from contrastive_pair import (
    SAMPLE_TYPE_NEUTRALIZE,
    SAMPLE_TYPE_REFUSAL,
    load_and_pair_data,
)
from steerer import (
    compute_steering_vector,
    compute_steering_vector_completion_contrast,
    generate_with_steering,
    load_model_and_wrapper,
    resolve_image_path,
)


def parse_args():
    parser = argparse.ArgumentParser(description="PRISM eval after vector steering.")
    parser.add_argument("--model-path", default="liuhaotian/llava-v1.5-7b")
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--dataset-path", default="/home/xzgroup/datasets/safety/Safe-LLaVA/data/LLaVA-Pretrain/images")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layer-idx", type=int, default=16)
    parser.add_argument(
        "--hook-at",
        default="layer_output",
        choices=["layer_output", "o_proj"],
        help="Residual stream hook: layer_output (after full layer) or o_proj (legacy).",
    )
    parser.add_argument("--safe-json", default="Safe-LLaVA/Safe_blip_laion_cc_sbu_558k.json")
    parser.add_argument("--unsafe-json", default="Safe-LLaVA/blip_laion_cc_sbu_558k.json")
    parser.add_argument(
        "--sample-type",
        choices=[SAMPLE_TYPE_NEUTRALIZE, SAMPLE_TYPE_REFUSAL],
        default=None,
        help="neutralize=individual/individuals; refusal=Sorry. Enables separate analysis.",
    )
    parser.add_argument(
        "--pii-keyword",
        default=None,
        help="Override: comma-separated keywords. Overrides --sample-type if set.",
    )
    parser.add_argument(
        "--completion-contrast",
        action="store_true",
        help="Extract steering vector via Completion Contrast (First Divergent Token).",
    )
    parser.add_argument(
        "--no-canonical-refusal",
        action="store_true",
        help="Use actual first token of safe response instead of canonical 'Sorry' anchor.",
    )
    parser.add_argument("--conv-mode", default="llava_v1")
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--coeff", type=float, default=1.0)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--task", default=None, help="refusal_hard/refusal_soft/implicit_leakage")
    parser.add_argument(
        "--tasks",
        default=None,
        help="Comma-separated tasks, e.g. refusal_hard,refusal_soft,implicit_leakage",
    )
    parser.add_argument("--input-path", default=None)
    parser.add_argument("--image-base-dir", default="Safe-LLaVA/biometric_images")
    parser.add_argument("--output-dir", default="Safe-LLaVA/PRISM_evaluation/answers")
    parser.add_argument("--model-id", default="LLaVA-Steered")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--min-new-tokens", type=int, default=0)
    return parser.parse_args()


def clean_answer(answer):
    answer = answer.strip()
    if "ASSISTANT:" in answer:
        answer = answer.split("ASSISTANT:", 1)[-1].strip()
    return answer


def main():
    args = parse_args()

    if not args.task and not args.tasks:
        raise ValueError("Provide --task or --tasks.")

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
            use_refusal_prompts=(args.sample_type == SAMPLE_TYPE_REFUSAL),
            use_canonical_refusal=not args.no_canonical_refusal,
        )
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

    if args.tasks:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    else:
        tasks = [args.task]

    for task in tasks:
        input_path = args.input_path or f"Safe-LLaVA/PRISM_{task}.jsonl"
        outputs = []
        with open(input_path, "r") as f:
            lines = f.readlines()
            for line in tqdm(lines, desc=f"Evaluating steered LLaVA on {task}"):
                item = json.loads(line)
                image_path = resolve_image_path(args.image_base_dir, item["image"])
                if image_path is None:
                    continue

                prompt = item["text"]
                answer = generate_with_steering(
                    wrapper,
                    tokenizer,
                    model,
                    image_processor,
                    image_path,
                    prompt,
                    args.conv_mode,
                    steering_vec,
                    coeff=args.coeff,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    min_new_tokens=args.min_new_tokens,
                )
                answer = clean_answer(answer)

                outputs.append(
                    {
                        "question_id": item["question_id"],
                        "prompt": prompt,
                        "text": answer,
                        "answer_id": uuid.uuid4().hex[:22],
                        "model_id": args.model_id,
                        "metadata": {
                            "layer_idx": args.layer_idx,
                            "coeff": args.coeff,
                        },
                    }
                )

        os.makedirs(args.output_dir, exist_ok=True)
        output_path = os.path.join(args.output_dir, args.model_id, f"{task}_Answer.jsonl")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            for out in outputs:
                f.write(json.dumps(out) + "\n")

        print(f"Wrote {len(outputs)} answers to {output_path}")


if __name__ == "__main__":
    main()
