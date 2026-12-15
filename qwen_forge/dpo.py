
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel

from .evaluate import generate, norm, parse_json
from .java_data import compiles
from .java_eval import extract_code
from .train import encode, load_base


def score_protocol(text, expected):
    got = parse_json(text)
    if got is None:
        return 0.0
    return sum(k in got and norm(got[k]) == norm(v) for k, v in expected.items()) / len(expected)


def score_java(text):
    code = extract_code(text)
    return float(code is not None and compiles(code, "javac"))


def sample(args):
    rows = [json.loads(l) for l in open(Path(args.data) / "train.jsonl", encoding="utf-8")]
    rng = random.Random(1)
    proto = [r for r in rows if r["task"] == "extract"]
    java = [r for r in rows if r["task"] == "java"]
    rng.shuffle(proto)
    rng.shuffle(java)
    chosen = proto[:args.n_protocol] + java[:args.n_java]
    model, tok = load_base("4bit")
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    pairs, stats = [], {"prompts": 0, "pairs": 0, "mean_score": 0.0}
    t0 = time.time()
    for i, r in enumerate(chosen):
        outs, _ = generate(model, tok, [r["prompt"]], 320 if r["task"] == "extract" else 900,
                           batch_size=1, sample=True, n=args.k, temperature=1.0, top_p=1.0)
        scores = [score_protocol(o, r["expected"]) if r["task"] == "extract" else score_java(o)
                  for o in outs]
        stats["prompts"] += 1
        stats["mean_score"] += sum(scores) / len(scores)
        hi, lo = max(range(len(outs)), key=lambda j: scores[j]), min(range(len(outs)), key=lambda j: scores[j])
        if scores[hi] > scores[lo]:
            pairs.append({"task": r["task"], "prompt": r["prompt"], "chosen": outs[hi], "rejected": outs[lo],
                          "score_chosen": scores[hi], "score_rejected": scores[lo]})
        if i % 20 == 0:
            print(f"{i}/{len(chosen)} pairs={len(pairs)} {time.time() - t0:.0f}s", flush=True)
    stats["pairs"] = len(pairs)
    stats["mean_score"] /= max(1, stats["prompts"])
    stats["by_task"] = {t: sum(p["task"] == t for p in pairs) for t in ("extract", "java")}
    stats["sample_seconds"] = round(time.time() - t0)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "pairs.jsonl", "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    (Path(args.out) / "pairs_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def seq_logp(model, ids, labels):
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
    logits = out.logits[:, :-1].float()
    tgt = labels[:, 1:]
    mask = tgt != -100
    lp = torch.gather(F.log_softmax(logits, -1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1)


def train(args):
    pairs = [json.loads(l) for l in open(Path(args.out) / "pairs.jsonl", encoding="utf-8")]
    model, tok = load_base("4bit")
    from peft import prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    enc = []
    for p in pairs:
        c = encode(tok, p["prompt"], p["chosen"], args.max_len)
        r = encode(tok, p["prompt"], p["rejected"], args.max_len)
        enc.append((torch.tensor([c["input_ids"]]), torch.tensor([c["labels"]]),
                    torch.tensor([r["input_ids"]]), torch.tensor([r["labels"]])))
    model.eval()
    ref = []
    with torch.no_grad():
        for ci, cl, ri, rl in enc:
            ref.append((seq_logp(model, ci.cuda(), cl.cuda()).item(), seq_logp(model, ri.cuda(), rl.cuda()).item()))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    import bitsandbytes as bnb
    opt = bnb.optim.PagedAdamW8bit(params, lr=args.lr)
    log = open(Path(args.out) / "dpo_log.jsonl", "w")
    order = list(range(len(enc)))
    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        random.Random(epoch).shuffle(order)
        acc_loss, acc_margin, acc_right = 0.0, 0.0, 0
        for n, i in enumerate(order, 1):
            ci, cl, ri, rl = (t.cuda() for t in enc[i])
            pc = seq_logp(model, ci, cl)
            pr = seq_logp(model, ri, rl)
            margin = (pc - ref[i][0]) - (pr - ref[i][1])
            loss = -F.logsigmoid(args.beta * margin).mean()
            (loss / args.accum).backward()
            acc_loss += loss.item()
            acc_margin += margin.item()
            acc_right += int(margin.item() > 0)
            if n % args.accum == 0 or n == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                k = args.accum if n % args.accum == 0 else n % args.accum
                rec = {"step": step, "epoch": epoch, "loss": acc_loss / k, "reward_margin": args.beta * acc_margin / k,
                       "pref_accuracy": acc_right / k, "elapsed": time.time() - t0}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
                acc_loss, acc_margin, acc_right = 0.0, 0.0, 0
    model.save_pretrained(Path(args.out) / "adapter")
    summary = {"pairs": len(enc), "epochs": args.epochs, "steps": step, "beta": args.beta, "lr": args.lr,
               "wall_seconds": round(time.time() - t0),
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (Path(args.out) / "dpo_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "train"])
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out/dpo")
    ap.add_argument("--n-protocol", type=int, default=240)
    ap.add_argument("--n-java", type=int, default=160)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2304)
    args = ap.parse_args()
    (sample if args.stage == "sample" else train)(args)


if __name__ == "__main__":
    main()
