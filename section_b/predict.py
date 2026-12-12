"""Run a model on job posts and write one JSON line per input row, in the same order.

Usage:
  python predict.py --model-dir <folder or Hugging Face repo> --input test.jsonl --output preds.jsonl

--model-dir can be a LoRA adapter (folder or HF repo with adapter_config.json), a merged model,
or a plain base model such as Qwen/Qwen3-1.7B (used for the "before fine-tuning" test).
Also writes <output>.raw.jsonl with the raw generated text and whether it parsed as JSON.
"""
import argparse

import torch
from transformers import AutoTokenizer

from common import FIELDS, build_prompt, extract_json, load_lm, normalize, read_jsonl, write_jsonl


def load_model(model_dir, dtype):
    """Load an adapter (merging it into its base model) or a normal model."""
    adapter_cfg = None
    try:
        from peft import PeftConfig
        adapter_cfg = PeftConfig.from_pretrained(model_dir)
    except Exception:
        pass  # not an adapter -> plain model
    if adapter_cfg is not None:
        from peft import PeftModel
        base = load_lm(adapter_cfg.base_model_name_or_path, dtype)
        model = PeftModel.from_pretrained(base, model_dir).merge_and_unload()
    else:
        model = load_lm(model_dir, dtype)
    try:
        tok = AutoTokenizer.from_pretrained(model_dir)
    except Exception:
        tok = AutoTokenizer.from_pretrained(adapter_cfg.base_model_name_or_path)
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = 16 on GPU, 4 on CPU")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "fp32"],
                    help="auto = fp16 on GPU (T4 has no bf16), fp32 on CPU")
    a = ap.parse_args()

    cuda = torch.cuda.is_available()
    dtype = torch.float16 if (a.dtype == "fp16" or (a.dtype == "auto" and cuda)) else torch.float32
    bs = a.batch_size or (16 if cuda else 4)

    model, tok = load_model(a.model_dir, dtype)
    model.to("cuda" if cuda else "cpu").eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # decoder-only models must be left-padded for generation

    rows = read_jsonl(a.input)
    preds, raws = [], []
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        enc = tok([build_prompt(r["input"]) for r in batch], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, text in zip(batch, texts):
            obj = extract_json(text)
            preds.append({"id": r["id"], "output": normalize(obj) if obj is not None else {k: None for k in FIELDS}})
            raws.append({"id": r["id"], "raw": text, "valid": obj is not None})
        print(f"{min(i + bs, len(rows))}/{len(rows)}", flush=True)

    write_jsonl(a.output, preds)
    write_jsonl(a.output + ".raw.jsonl", raws)
    print(f"wrote {a.output} ({sum(r['valid'] for r in raws)}/{len(raws)} valid JSON)")


if __name__ == "__main__":
    main()
