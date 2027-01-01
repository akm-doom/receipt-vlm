import json
import re
from rapidfuzz import fuzz

FIELDS = ["subtotal", "tax", "total"]


def parse_json(text):
    """Turn the model's raw text into a dict. Returns None if it isn't valid JSON."""
    text = str(text).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)   # remove a ```json fence at the start
    text = re.sub(r"\s*```$", "", text)            # remove a ``` fence at the end
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def digits(x):
    """Keep only the digits: 'Rp 75,000' -> '75000'. Makes number formats comparable."""
    return re.sub(r"\D", "", str(x or ""))


def clean_name(x):
    """Lower-case, no punctuation, single spaces: 'Ice  Lemon-Tea' -> 'ice lemontea'."""
    x = re.sub(r"[^a-z0-9 ]", "", str(x or "").lower())
    return " ".join(x.split())


def get_items(d):
    """The list of item dicts from a prediction, ignoring anything malformed."""
    items = d.get("items", [])
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []
def match_items(pred_items, gold_items, threshold=85):
    """Count true items that have a predicted item with a similar name AND same price."""
    used = set()
    tp = 0
    for g in gold_items:
        best_score, best_j = 0, None
        for j, p in enumerate(pred_items):
            if j in used:
                continue
            s = fuzz.ratio(clean_name(p.get("name")), clean_name(g.get("name")))
            if s > best_score:
                best_score, best_j = s, j
        if (best_j is not None and best_score >= threshold
                and digits(pred_items[best_j].get("price")) == digits(g.get("price"))):
            used.add(best_j)
            tp += 1
    return tp


def prf(tp, fp, fn):
    """Precision, recall and F1 from counts (as percentages)."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(100 * p, 1), round(100 * r, 1), round(100 * f, 1)
def score(preds, golds):
    """preds: {id: raw model text}, golds: {id: target dict}.
    Returns (summary, per_receipt)."""
    counts = {k: [0, 0, 0] for k in FIELDS + ["items"]}   # [tp, fp, fn]
    valid = exact = 0
    per_receipt = []
    for rid, gold in golds.items():
        pred = parse_json(preds.get(rid, ""))
        is_valid = pred is not None
        valid += is_valid
        pred = pred or {}

        fields_ok = True
        for k in FIELDS:
            g, p = digits(gold.get(k)), digits(pred.get(k))
            if g and p == g:
                counts[k][0] += 1                 # right
            else:
                if p:
                    counts[k][1] += 1             # predicted something wrong
                if g:
                    counts[k][2] += 1             # missed the real value
            fields_ok = fields_ok and (p == g)

        g_items, p_items = get_items(gold), get_items(pred)
        tp = match_items(p_items, g_items)
        counts["items"][0] += tp
        counts["items"][1] += len(p_items) - tp
        counts["items"][2] += len(g_items) - tp

        is_exact = is_valid and fields_ok and tp == len(g_items) == len(p_items)
        exact += is_exact
        per_receipt.append({"id": rid, "valid_json": is_valid, "exact": is_exact,
                            "items_right": tp, "items_true": len(g_items),
                            "items_pred": len(p_items)})

    n = len(golds)
    summary = {f"{k}_f1": prf(*counts[k])[2] for k in FIELDS + ["items"]}
    summary["exact_match"] = round(100 * exact / n, 1)
    summary["valid_json"] = round(100 * valid / n, 1)
    return summary, per_receipt
