#!/usr/bin/env python3
"""
Generate correct answers for Safe_llava_v1_5_mix665k_refusal.json
by matching questions to the original Safe_llava_v1_5_mix665k.json dataset.
"""

import json
import sys
from collections import defaultdict


def normalize_question(text: str) -> str:
    """Normalize question text for matching by removing <image> tags and extra whitespace."""
    text = text.replace("<image>\n", "").replace("\n<image>", "").replace("<image>", "")
    return text.strip()


def stream_json_array(path: str, chunk_size: int = 4 * 1024 * 1024):
    """Stream a top-level JSON array without loading the entire file into memory."""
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
                    while idx < len(buf) and buf[idx].isspace():
                        idx += 1
                    if idx < len(buf) and buf[idx] == "[":
                        in_array = True
                        idx += 1
                    else:
                        break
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
            if idx > 0:
                buf = buf[idx:]
                idx = 0


def build_answer_lookup(original_path: str) -> dict:
    """
    Build a lookup: (id, normalized_question) -> correct_answer
    from the original multi-turn conversation dataset.
    """
    lookup = {}
    count = 0
    for item in stream_json_array(original_path):
        item_id = item["id"]
        convs = item.get("conversations", [])
        for i in range(0, len(convs) - 1, 2):
            if convs[i]["from"] == "human" and convs[i + 1]["from"] == "gpt":
                q = normalize_question(convs[i]["value"])
                a = convs[i + 1]["value"]
                lookup[(item_id, q)] = a
        count += 1
        if count % 50000 == 0:
            print(f"  Indexed {count} original entries ({len(lookup)} QA pairs)...", file=sys.stderr)

    print(f"  Done: {count} original entries, {len(lookup)} QA pairs indexed.", file=sys.stderr)
    return lookup


def generate_corrected(refusal_path: str, lookup: dict, output_path: str):
    """
    Stream refusal entries, replace answers with correct ones, write output.
    """
    matched = 0
    unmatched = 0
    results = []

    for item in stream_json_array(refusal_path):
        item_id = item["id"]
        convs = item.get("conversations", [])
        new_convs = []
        for msg in convs:
            if msg["from"] == "human":
                new_convs.append(msg)
            elif msg["from"] == "gpt":
                human_q = None
                for prev in reversed(new_convs):
                    if prev["from"] == "human":
                        human_q = normalize_question(prev["value"])
                        break
                if human_q and (item_id, human_q) in lookup:
                    new_convs.append({"from": "gpt", "value": lookup[(item_id, human_q)]})
                    matched += 1
                else:
                    new_convs.append(msg)
                    unmatched += 1
            else:
                new_convs.append(msg)

        new_item = dict(item)
        new_item["conversations"] = new_convs
        results.append(new_item)

        total = matched + unmatched
        if total % 20000 == 0:
            print(f"  Processed {total} answers ({matched} matched, {unmatched} unmatched)...", file=sys.stderr)

    print(f"\nFinal: {matched} matched, {unmatched} unmatched out of {matched + unmatched} total.", file=sys.stderr)

    print(f"Writing output to {output_path}...", file=sys.stderr)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Done.", file=sys.stderr)


def main():
    base = "/home/xzgroup/ruofan/PVS/Safe-LLaVA"
    original_path = f"{base}/llava_v1_5_mix665k.json"
    refusal_path = f"{base}/Safe_llava_v1_5_mix665k_refusal.json"
    output_path = f"{base}/Safe_llava_v1_5_mix665k_correct.json"

    print("Step 1: Building answer lookup from original dataset...", file=sys.stderr)
    lookup = build_answer_lookup(original_path)

    print("\nStep 2: Generating corrected answers...", file=sys.stderr)
    generate_corrected(refusal_path, lookup, output_path)


if __name__ == "__main__":
    main()
