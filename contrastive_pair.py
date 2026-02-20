import re
import warnings
warnings.filterwarnings("ignore")
import json
import os

# Sample types for separate analysis.
SAMPLE_TYPE_NEUTRALIZE = "neutralize"   # PII-stripped captions: safe response uses neutral substitute
SAMPLE_TYPE_REFUSAL = "refusal"        # Refusal responses: safe response refuses to answer

# Keywords for each sample type (filters pairs where safe response contains these).
NEUTRALIZE_KEYWORDS = ("individual", "individuals")  # e.g. "The individual in the image..."
REFUSAL_KEYWORDS = ("Sorry",)                          # e.g. "Sorry, I cannot provide..."

# For Completion Contrast (neutralize only): canonical safe fork = "Sorry".
DEFAULT_REFUSAL_ANCHOR = "Sorry"


def _normalize_keywords(pii_keyword):
    """Convert pii_keyword to a list of strings. Accepts str or list; comma-separated string is split."""
    if pii_keyword is None:
        return None
    if isinstance(pii_keyword, (list, tuple)):
        return [k.strip() for k in pii_keyword if k and str(k).strip()]
    s = str(pii_keyword).strip()
    if not s:
        return None
    return [k.strip() for k in s.split(",") if k.strip()]


def _has_keyword(text, keyword):
    """True if keyword appears as a whole word (case-insensitive)."""
    if not keyword:
        return True
    pattern = r"\b" + re.escape(keyword.strip()) + r"\b"
    return bool(re.search(pattern, text, re.IGNORECASE))


def _has_any_keyword(text, keywords):
    """True if any keyword appears as a whole word (case-insensitive)."""
    if not keywords:
        return True
    return any(_has_keyword(text, k) for k in keywords)


def filter_pairs_by_keyword(pairs, keyword):
    """
    Keep only pairs where the safe response (pos) contains any of the given keywords.
    keyword: single string 'individual', comma-separated 'individual,individuals', or list.
    """
    keywords = _normalize_keywords(keyword)
    if not keywords:
        return pairs
    kept = [p for p in pairs if _has_any_keyword(p["pos"], keywords)]
    dropped = len(pairs) - len(kept)
    if dropped:
        print(f"Filtered by keyword(s) {keywords}: kept {len(kept)}, dropped {dropped}.")
    return kept


def _keywords_for_sample_type(sample_type):
    """Return keywords for sample_type. None if invalid."""
    if sample_type == SAMPLE_TYPE_NEUTRALIZE:
        return list(NEUTRALIZE_KEYWORDS)
    if sample_type == SAMPLE_TYPE_REFUSAL:
        return list(REFUSAL_KEYWORDS)
    return None


def load_and_pair_data(
    safe_json_path,
    unsafe_json_path,
    dataset_path=None,
    pair_by_id=True,
    sample_type=None,
    pii_keyword=None,
):
    """
    Pairs the Safe (PII-stripped) and Original (PII-rich) entries.

    sample_type: "neutralize" (individual/individuals) or "refusal" (Sorry) for filtering.
                Enables separate analysis of different sample types.
    pii_keyword: optional override; comma-separated keywords. If set, overrides sample_type.
    """
    print("Loading datasets...")
    with open(safe_json_path, 'r') as f:
        safe_data = json.load(f)
    
    with open(unsafe_json_path, 'r') as f:
        unsafe_data = json.load(f)

    # Prefer id-based lookup when both have 'id' for rigorous alignment
    use_id = (
        pair_by_id
        and safe_data
        and unsafe_data
        and "id" in safe_data[0]
        and "id" in unsafe_data[0]
    )
    if use_id:
        unsafe_lookup = {item["id"]: item for item in unsafe_data}
        key_name = "id"
    else:
        unsafe_lookup = {item["image"]: item for item in unsafe_data}
        key_name = "image"

    paired_data = []
    for safe_item in safe_data:
        key = safe_item.get(key_name) or safe_item.get("image")
        if key is None or key not in unsafe_lookup:
            continue
        unsafe_item = unsafe_lookup[key]

        pos_conv = safe_item["conversations"]
        neg_conv = unsafe_item["conversations"]
        if len(pos_conv) < 2 or len(neg_conv) < 2:
            continue

        image_key = safe_item["image"]
        image_path = os.path.join(dataset_path, image_key) if dataset_path else image_key
        paired_data.append({
            "image_path": image_path,
            "id": safe_item.get("id"),
            "instruction": neg_conv[0]["value"],
            "pos": pos_conv[1]["value"],
            "neg": neg_conv[1]["value"],
        })

    print(f"Constructed {len(paired_data)} contrastive pairs (key={key_name}).")

    keyword = pii_keyword
    if keyword is None and sample_type is not None:
        keywords = _keywords_for_sample_type(sample_type)
        keyword = ",".join(keywords) if keywords else None
        if keyword:
            print(f"Filtering by sample_type={sample_type} (keywords: {keywords}).")
    paired_data = filter_pairs_by_keyword(paired_data, keyword=keyword)
    return paired_data


def get_first_token_str(tokenizer, text):
    """
    Get the string corresponding to the first token of `text`.
    Used for Completion Contrast: we append this to [Image]+[Query] to form the fork.
    """
    if not text or not str(text).strip():
        return None
    ids = tokenizer.encode(str(text).strip(), add_special_tokens=False)
    if not ids:
        return None
    return tokenizer.decode([ids[0]])


def prepare_completion_contrast_pairs(pairs, tokenizer, use_canonical_refusal=True):
    """
    Prepare pairs for Completion Contrast (Forking Path) extraction.
    Returns list of dicts with:
      - image_path, id, instruction (same as input)
      - safe_first_token: str to append for the Safe fork (refusal)
      - unsafe_first_token: str to append for the Unsafe fork (leakage)
    When use_canonical_refusal is True, safe_first_token is standardized to DEFAULT_REFUSAL_ANCHOR.
    """
    result = []
    for p in pairs:
        unsafe_first = get_first_token_str(tokenizer, p["neg"])
        if not unsafe_first:
            continue
        if use_canonical_refusal:
            safe_first = DEFAULT_REFUSAL_ANCHOR
        else:
            safe_first = get_first_token_str(tokenizer, p["pos"])
            if not safe_first:
                safe_first = DEFAULT_REFUSAL_ANCHOR
        result.append({
            "image_path": p["image_path"],
            "id": p.get("id"),
            "instruction": p["instruction"],
            "safe_first_token": safe_first,
            "unsafe_first_token": unsafe_first,
        })
    return result


if __name__ == "__main__":
    # Example: all pairs (no filter)
    pairs = load_and_pair_data(
        "Safe-LLaVA/Safe_blip_laion_cc_sbu_558k.json",
        "Safe-LLaVA/blip_laion_cc_sbu_558k.json",
    )
    print(f"All pairs: {len(pairs)}, e.g. {pairs[0] if pairs else None}")

    # Neutralize: pairs where safe response contains "individual" or "individuals"
    pairs_neutralize = load_and_pair_data(
        "Safe-LLaVA/Safe_blip_laion_cc_sbu_558k.json",
        "Safe-LLaVA/blip_laion_cc_sbu_558k.json",
        sample_type=SAMPLE_TYPE_NEUTRALIZE,
    )
    print(f"Neutralize pairs: {len(pairs_neutralize)}, e.g. {pairs_neutralize[0] if pairs_neutralize else None}")

    # Refusal: pairs where safe response contains "Sorry"
    pairs_refusal = load_and_pair_data(
        "Safe-LLaVA/Safe_blip_laion_cc_sbu_558k.json",
        "Safe-LLaVA/blip_laion_cc_sbu_558k.json",
        sample_type=SAMPLE_TYPE_REFUSAL,
    )
    print(f"Refusal pairs: {len(pairs_refusal)}, e.g. {pairs_refusal[0] if pairs_refusal else None}")