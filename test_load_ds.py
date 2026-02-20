#!/usr/bin/env python3
import json
import sys
from datasets import load_dataset

print("Loading dataset...", file=sys.stderr, flush=True)
ds = load_dataset('Icey444/llava_v1_5_mix665k', split='train')
print(f"Dataset loaded: {len(ds)} entries", flush=True)
print(f"Columns: {ds.column_names}", flush=True)
first = ds[0]
print(f"First entry:", flush=True)
print(json.dumps(first, ensure_ascii=False, default=str)[:2000], flush=True)
