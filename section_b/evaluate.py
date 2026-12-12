"""Score predictions against the gold test file and print a Markdown comparison table.

Usage:
  python evaluate.py --gold data/test.jsonl \
      --preds base=preds_base.jsonl --preds finetuned=preds_ft.jsonl --show-errors finetuned=5
"""
import argparse
import json
import os

from common import FIELDS, compute_metrics, normalize, read_jsonl, values_equal


def load_preds(path, gold_ids):
    preds = {r["id"]: r["output"] for r in read_jsonl(path)}
    raw_path = path + ".raw.jsonl"
    valid = {r["id"]: r["valid"] for r in read_jsonl(raw_path)} if os.path.exists(raw_path) else {}
    return preds, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--preds", action="append", required=True, help="name=path (repeat for several models)")
    ap.add_argument("--show-errors", default="", help="name=N : print N wrong examples for that model")
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()

    gold = read_jsonl(a.gold)
    results = {}
    for spec in a.preds:
        name, path = spec.split("=", 1)
        preds, valid = load_preds(path, [g["id"] for g in gold])
        missing = [g["id"] for g in gold if g["id"] not in preds]
        if missing:
            print(f"WARNING {name}: {len(missing)} gold ids have no prediction")
        golds = [g["output"] for g in gold]
        ps = [preds.get(g["id"], {}) for g in gold]
        v = [valid.get(g["id"], g["id"] in preds) for g in gold]
        results[name] = compute_metrics(golds, ps, v)

    print("\n| Model | Valid JSON % | Field F1 | Exact match % |\n|---|---|---|---|")
    for name, m in results.items():
        print(f"| {name} | {m['valid_json_pct']} | {m['field_f1']} | {m['exact_match']} |")
    print("\nPer-field accuracy (%):")
    print("| Field | " + " | ".join(results) + " |\n|---|" + "---|" * len(results))
    for k in FIELDS:
        print(f"| {k} | " + " | ".join(str(m["per_field_accuracy"][k]) for m in results.values()) + " |")

    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {a.out}")

    if a.show_errors:
        name, n = a.show_errors.split("=")
        path = dict(s.split("=", 1) for s in a.preds)[name]
        preds, _ = load_preds(path, None)
        shown = 0
        for g in gold:
            p = normalize(preds.get(g["id"], {}))
            wrong = [k for k in FIELDS if not values_equal(k, normalize(g["output"])[k], p[k])]
            if wrong and shown < int(n):
                shown += 1
                print(f"\n--- ERROR {shown}: {g['id']} (wrong fields: {', '.join(wrong)})")
                print(g["input"])
                for k in wrong:
                    print(f"  {k}: gold={normalize(g['output'])[k]!r}  predicted={p[k]!r}")


if __name__ == "__main__":
    main()
