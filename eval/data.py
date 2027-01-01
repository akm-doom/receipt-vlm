"""Load CORD and convert its labels to our flat schema."""
import json
from datasets import load_dataset

# Downloads ~2.3 GB the first time, then uses the cached copy.
ds = load_dataset("naver-clova-ix/cord-v2")


def as_list(x):
    """Always return a list: None -> [], a single dict -> [dict], a list -> itself."""
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def as_text(x):
    """Turn a value into a clean string. Lists are joined with spaces."""
    if x is None:
        return ""
    if isinstance(x, list):
        return " ".join(as_text(v) for v in x)
    if isinstance(x, dict):
        return " ".join(as_text(v) for v in x.values())
    return str(x).strip()


def first_dict(x):
    """sub_total / total are usually a dict, but sometimes a list of dicts."""
    for item in as_list(x):
        if isinstance(item, dict):
            return item
    return {}


def to_flat_schema(parse):
    """CORD gt_parse dict -> our simple schema dict."""
    items = []
    for m in as_list(parse.get("menu")):
        if not isinstance(m, dict):
            continue
        items.append({
            "name":  as_text(m.get("nm")),
            "qty":   as_text(m.get("cnt")),
            "price": as_text(m.get("price")),
        })
    sub = first_dict(parse.get("sub_total"))
    tot = first_dict(parse.get("total"))
    return {
        "items":    items,
        "subtotal": as_text(sub.get("subtotal_price")),
        "tax":      as_text(sub.get("tax_price")),
        "total":    as_text(tot.get("total_price")),
    }


def golds_for(split):
    """Correct answers for a split: {receipt id: target dict}."""
    return {i: to_flat_schema(json.loads(ex["ground_truth"])["gt_parse"])
            for i, ex in enumerate(ds[split])}
