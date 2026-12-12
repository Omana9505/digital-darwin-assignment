"""LoRA fine-tuning for job-post normalisation (runs on a free Colab / Kaggle T4).

Usage (Colab):
  python train.py --model Qwen/Qwen3-1.7B --out outputs/lora --hub-repo <your-hf-username>/jobpost-qwen3-lora

What happens:
  1. Each row becomes  prompt (instruction + post)  +  answer (the JSON)  +  end-of-text token.
  2. Loss is computed only on the answer tokens (prompt tokens get label -100, which means "ignore").
  3. The base weights are frozen; only small LoRA matrices (A, B) are trained.
  4. fp16 mixed precision (a T4 has no bf16). The base model is loaded in fp32 so that the
     trainable LoRA weights are fp32 and the fp16 gradient scaler works.
"""
import argparse
import json
import os

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

from common import build_prompt, load_lm, read_jsonl


class JobDataset(Dataset):
    def __init__(self, rows, tok, max_len):
        self.items, self.truncated = [], 0
        for r in rows:
            p = tok(build_prompt(r["input"]), add_special_tokens=False)["input_ids"]
            t = tok(json.dumps(r["output"], ensure_ascii=False) + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids, labels = p + t, [-100] * len(p) + t
            if len(ids) > max_len:
                self.truncated += 1
                ids, labels = ids[:max_len], labels[:max_len]
            self.items.append({"input_ids": ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            lab[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return collate


def plot_loss(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [(h["step"], h["loss"]) for h in history if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    plt.figure(figsize=(7, 4))
    if tr:
        plt.plot(*zip(*tr), label="train loss")
    if ev:
        plt.plot(*zip(*ev), "o-", label="validation loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.title("LoRA fine-tuning loss")
    plt.tight_layout()
    plt.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="outputs/lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1, help="for quick smoke tests")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=640)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--hub-repo", default="", help="e.g. username/jobpost-qwen3-lora (login first)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    set_seed(a.seed)

    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_lm(a.model, torch.float32)

    lora = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = JobDataset(read_jsonl(a.train), tok, a.max_len)
    val_ds = JobDataset(read_jsonl(a.val), tok, a.max_len)
    print(f"train={len(train_ds)} val={len(val_ds)} truncated={train_ds.truncated + val_ds.truncated}")

    steps_per_epoch = max(1, len(train_ds) // (a.batch_size * a.grad_accum))
    total_steps = a.max_steps if a.max_steps > 0 else int(steps_per_epoch * a.epochs)
    args = TrainingArguments(
        output_dir=os.path.join(a.out, "checkpoints"), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * total_steps)), weight_decay=0.0, fp16=cuda, logging_steps=10, eval_strategy="epoch",
        save_strategy="no", report_to="none", seed=a.seed, remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=make_collator(tok.pad_token_id))
    trainer.train()

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(os.path.join(a.out, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    plot_loss(trainer.state.log_history, os.path.join(a.out, "loss_curve.png"))
    print(f"saved adapter + loss_curve.png to {a.out}")

    if a.hub_repo:
        model.push_to_hub(a.hub_repo)
        tok.push_to_hub(a.hub_repo)
        print(f"pushed to https://huggingface.co/{a.hub_repo}")


if __name__ == "__main__":
    main()
