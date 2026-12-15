
from __future__ import annotations

import argparse
import gc
import json
import time

import torch
from peft import PeftModel

from .train import load_base

BENCH_PROMPT = ("Write a Java method that returns the n-th Fibonacci number using "
                "iteration, with a short explanation.")


def chat(model, tok, prompt, max_new_tokens=512, greedy=True):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    torch.cuda.synchronize()
    t0 = time.time()
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=not greedy,
                         pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    dt = time.time() - t0
    new = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True), len(new) / dt, len(new)


def bench_mode(name, model, tok, n_tokens=256):
    chat(model, tok, "Say hi.", max_new_tokens=8)
    _, tps, n = chat(model, tok, BENCH_PROMPT, max_new_tokens=n_tokens)
    mem = torch.cuda.max_memory_allocated() / 2**30
    print(f"{name}: {tps:.1f} tok/s over {n} tokens, peak {mem:.1f} GB", flush=True)
    return {"mode": name, "tokens_per_s": round(tps, 1), "tokens": n, "peak_mem_gb": round(mem, 2)}


def free():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--merge-to", default=None)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-out", default="results/speed.json")
    args = ap.parse_args()

    if args.prompt:
        model, tok = load_base("4bit")
        model = PeftModel.from_pretrained(model, args.adapter).eval()
        print(chat(model, tok, args.prompt)[0])
        return

    if args.bench:
        rows = []
        model, tok = load_base("4bit")
        rows.append(bench_mode("4-bit base", model, tok))
        model = PeftModel.from_pretrained(model, args.adapter).eval()
        rows.append(bench_mode("4-bit base + LoRA adapter (unmerged)", model, tok))
        del model
        free()
        model, tok = load_base("none")
        rows.append(bench_mode("bf16 base", model, tok))
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
        rows.append(bench_mode("bf16 base with adapter merged", model, tok))
        del model
        free()
        json.dump(rows, open(args.bench_out, "w"), indent=2)
        return

    if args.merge_to:
        model, tok = load_base("none")
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        model.save_pretrained(args.merge_to, safe_serialization=True)
        tok.save_pretrained(args.merge_to)
        print(f"merged model written to {args.merge_to}")


if __name__ == "__main__":
    main()
