"""Shared helpers for Section B: schema, prompt, JSON parsing and metrics."""
import json

FIELDS = ["role_category", "work_mode", "company", "location",
          "min_experience_years", "salary_lpa_max"]
NUMERIC = {"min_experience_years", "salary_lpa_max"}
ROLE_CATEGORIES = ["software_engineering", "data_ai", "product", "design",
                   "sales", "marketing", "operations", "finance_hr"]
WORK_MODES = ["onsite", "hybrid", "remote"]

INSTRUCTION = (
    "Extract structured information from the Indian job post below. "
    "Reply with only a JSON object with these keys: "
    "role_category (one of software_engineering, data_ai, product, design, sales, "
    "marketing, operations, finance_hr), work_mode (onsite, hybrid or remote), "
    "company, location (city), min_experience_years (number), salary_lpa_max (number). "
    "Use null for any field that is not in the post."
)


def build_prompt(text: str) -> str:
    """The exact prompt used for training, the base-model test and predict.py."""
    return f"{INSTRUCTION}\n\nJob post:\n{text}\n\nJSON:\n"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def extract_json(text: str):
    """Return the first JSON object found in text (dict), or None if there is none."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def normalize(obj):
    """Keep only the 6 schema fields; missing -> None; numeric strings -> numbers."""
    obj = obj if isinstance(obj, dict) else {}
    out = {}
    for k in FIELDS:
        v = obj.get(k)
        if k in NUMERIC and isinstance(v, str):
            try:
                v = float(v.strip())
            except ValueError:
                pass
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        out[k] = v
    return out


def values_equal(field, a, b):
    if a is None or b is None:
        return a is None and b is None
    if field in NUMERIC:
        try:
            return abs(float(a) - float(b)) < 1e-6
        except (TypeError, ValueError):
            return False
    return str(a).strip().casefold() == str(b).strip().casefold()


def compute_metrics(golds, preds, valid):
    """golds/preds: lists of dicts (6 fields). valid: list of bool (output parsed as JSON).

    valid_json_pct : % of outputs that parsed as a JSON object
    field_f1       : micro F1 over non-null values. TP = predicted non-null value is correct;
                     FP = predicted non-null value is wrong (or gold is null);
                     FN = gold non-null value was not predicted correctly.
    exact_match    : % of rows where all 6 fields (including nulls) are right
    """
    n = len(golds)
    tp = fp = fn = exact = 0
    per_field = {k: 0 for k in FIELDS}
    for g, p in zip(golds, preds):
        g, p = normalize(g), normalize(p)
        ok_all = True
        for k in FIELDS:
            eq = values_equal(k, g[k], p[k])
            per_field[k] += eq
            ok_all &= eq
            if p[k] is not None and eq:
                tp += 1
            elif p[k] is not None:
                fp += 1
            if g[k] is not None and not eq:
                fn += 1
        exact += ok_all
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "n": n,
        "valid_json_pct": round(100 * sum(valid) / n, 2),
        "field_f1": round(100 * f1, 2),
        "field_precision": round(100 * prec, 2),
        "field_recall": round(100 * rec, 2),
        "exact_match": round(100 * exact / n, 2),
        "per_field_accuracy": {k: round(100 * v / n, 2) for k, v in per_field.items()},
    }


def load_lm(path, dtype):
    """AutoModelForCausalLM.from_pretrained that works on old (torch_dtype) and new (dtype) transformers."""
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
