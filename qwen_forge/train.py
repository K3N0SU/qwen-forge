
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainerCallback, TrainingArguments)

BASE = "Qwen/Qwen3-4B-Instruct-2507"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_base(quant: str = "4bit"):
    kw = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if quant == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    elif quant == "8bit":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, **kw)
    tok = AutoTokenizer.from_pretrained(BASE)
    return model, tok


def encode(tok, prompt: str, answer: str, max_len: int):
    p = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                add_generation_prompt=True)
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:max_len]
    labels = ([-100] * len(p_ids) + a_ids)[:max_len]
    return {"input_ids": ids, "labels": labels}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


class JsonLog(TrainerCallback):
    def __init__(self, path):
        self.path = path
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        rec = dict(logs or {})
        rec["step"] = state.global_step
        rec["elapsed"] = time.time() - self.t0
        rec["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out/qlora-r32")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=None)
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"])
    ap.add_argument("--max-len", type=int, default=2304)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=96)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="use only N training rows (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, tok = load_base(args.quant)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha or 2 * args.rank, lora_dropout=0.05,
                      target_modules=TARGETS, task_type="CAUSAL_LM", bias="none")
    model = get_peft_model(model, lcfg)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params {trainable / 1e6:.1f}M of {total / 1e9:.2f}B")

    rows = [json.loads(l) for l in open(Path(args.data) / "train.jsonl", encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    train = [encode(tok, r["prompt"], r["answer"], args.max_len) for r in rows]
    ev_rows = ([json.loads(l) for l in open(Path(args.data) / "eval_protocol.jsonl", encoding="utf-8")]
               + [json.loads(l) for l in open(Path(args.data) / "eval_java_loss.jsonl", encoding="utf-8")])
    random.Random(0).shuffle(ev_rows)
    evals = [encode(tok, r["prompt"], r["answer"], args.max_len) for r in ev_rows[:args.eval_n]]
    n_tok = sum(len(x["input_ids"]) for x in train)
    n_sup = sum(sum(1 for l in x["labels"] if l != -100) for x in train)
    print(f"train rows {len(train)}, tokens {n_tok}, supervised tokens {n_sup}")

    targs = TrainingArguments(
        output_dir=str(out / "ckpt"), per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=1, gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_steps=20, weight_decay=0.0,
        optim="paged_adamw_8bit", bf16=True, logging_steps=5, eval_strategy="steps",
        eval_steps=args.eval_steps, save_strategy="no", report_to=[], seed=args.seed,
        group_by_length=True, dataloader_num_workers=0, remove_unused_columns=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    log_path = out / "log.jsonl"
    log_path.unlink(missing_ok=True)
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=evals,
                      data_collator=Collator(tok.pad_token_id), callbacks=[JsonLog(log_path)])
    t0 = time.time()
    first_eval = trainer.evaluate()
    with open(log_path, "a") as f:
        f.write(json.dumps({"step": 0, **first_eval}) + "\n")
    trainer.train()
    wall = time.time() - t0
    model.save_pretrained(out / "adapter")
    summary = {"rank": args.rank, "alpha": lcfg.lora_alpha, "quant": args.quant,
               "trainable_params": trainable, "train_rows": len(train), "train_tokens_per_epoch": n_tok,
               "supervised_tokens_per_epoch": n_sup, "epochs": args.epochs,
               "steps": trainer.state.global_step, "wall_seconds": round(wall),
               "tokens_per_second": round(n_tok * args.epochs / wall),
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "eval_loss_before": first_eval["eval_loss"]}
    final = trainer.evaluate()
    summary["eval_loss_after"] = final["eval_loss"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
