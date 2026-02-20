#!/usr/bin/env python3
import argparse
import json
from collections import Counter, defaultdict
from typing import Dict, Generator, Iterable, List, Tuple


def iter_json_array(path: str, chunk_size: int = 2 * 1024 * 1024) -> Generator[dict, None, None]:
    """
    Stream a top-level JSON array without loading into memory.
    Works for giant single-line JSON files.
    """
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as f:
        buf = ""
        idx = 0
        in_array = False
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            buf += chunk
            while True:
                if not in_array:
                    # Find start of array
                    while idx < len(buf) and buf[idx].isspace():
                        idx += 1
                    if idx < len(buf) and buf[idx] == "[":
                        in_array = True
                        idx += 1
                    else:
                        break
                # Skip whitespace and commas between elements
                while idx < len(buf) and (buf[idx].isspace() or buf[idx] == ","):
                    idx += 1
                if idx >= len(buf):
                    break
                if buf[idx] == "]":
                    return
                try:
                    obj, next_idx = decoder.raw_decode(buf, idx)
                except json.JSONDecodeError:
                    break
                idx = next_idx
                yield obj
            # Trim consumed buffer to keep memory bounded
            if idx > 0:
                buf = buf[idx:]
                idx = 0


def summarize_items(items: Iterable[dict], max_items: int) -> Tuple[Dict[str, int], Dict[str, Counter], Dict[str, List[int]], List[dict]]:
    key_counts: Dict[str, int] = Counter()
    nested_key_counts: Dict[str, Counter] = defaultdict(Counter)
    conv_lengths: Dict[str, List[int]] = defaultdict(list)
    examples: List[dict] = []

    for i, item in enumerate(items, start=1):
        for k in item.keys():
            key_counts[k] += 1
        if "conversations" in item and isinstance(item["conversations"], list):
            conv = item["conversations"]
            conv_lengths["conversations"].append(len(conv))
            if conv:
                for msg in conv:
                    if isinstance(msg, dict):
                        for mk in msg.keys():
                            nested_key_counts["conversations"].update([mk])
        if i <= 3:
            examples.append(item)
        if i >= max_items:
            break
    return key_counts, nested_key_counts, conv_lengths, examples


def describe_stats(values: List[int]) -> str:
    if not values:
        return "n=0"
    values = sorted(values)
    n = len(values)
    return f"n={n}, min={values[0]}, p50={values[n//2]}, max={values[-1]}"


def compare(path_a: str, path_b: str, max_items: int) -> None:
    stats = []
    for path in [path_a, path_b]:
        items = iter_json_array(path)
        key_counts, nested_key_counts, conv_lengths, examples = summarize_items(items, max_items)
        stats.append((path, key_counts, nested_key_counts, conv_lengths, examples))

    for path, key_counts, nested_key_counts, conv_lengths, examples in stats:
        print("=" * 80)
        print(f"FILE: {path}")
        print("Top-level keys (presence counts in sample):")
        for k, v in key_counts.most_common():
            print(f"  - {k}: {v}")
        if "conversations" in nested_key_counts:
            print("Conversation message keys (presence counts in sample):")
            for k, v in nested_key_counts["conversations"].most_common():
                print(f"  - {k}: {v}")
        if "conversations" in conv_lengths:
            print("Conversation length stats (sample):")
            print(f"  - {describe_stats(conv_lengths['conversations'])}")
        print("Examples (first 1-3 items):")
        for ex in examples:
            print(json.dumps(ex, ensure_ascii=False))

    # Side-by-side differences based on sampled stats
    print("=" * 80)
    print("COMPARISON (sample-based)")
    keys_a = set(stats[0][1].keys())
    keys_b = set(stats[1][1].keys())
    print(f"Keys only in A: {sorted(keys_a - keys_b)}")
    print(f"Keys only in B: {sorted(keys_b - keys_a)}")
    print("Conversation length (A vs B):")
    print(f"  - A: {describe_stats(stats[0][3].get('conversations', []))}")
    print(f"  - B: {describe_stats(stats[1][3].get('conversations', []))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Safe-LLaVA dataset JSON array structures.")
    parser.add_argument("--a", required=True, help="Path to dataset A (e.g., Safe_llava_v1_5_mix665k.json)")
    parser.add_argument("--b", required=True, help="Path to dataset B (e.g., Safe_blip_laion_cc_sbu_558k.json)")
    parser.add_argument("--max-items", type=int, default=2000, help="Max items to sample from each dataset")
    args = parser.parse_args()
    compare(args.a, args.b, args.max_items)


if __name__ == "__main__":
    main()
