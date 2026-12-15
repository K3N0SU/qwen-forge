
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import torch

from .java_eval import extract_code, run_many
from .java_tasks import TASKS
from .rag import augment
from .train import load_base

JAVA_SUFFIX = ("\n\nReturn the complete Java source for class `Solution` (with any imports) "
               "in a single ```java code block.")


def norm(v):
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, list):
        return [norm(x) for x in v]
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    return v


def parse_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, batch_size=8, sample=False, n=1,
             temperature=0.8, top_p=0.95):
    tok.padding_side = "left"
    outs, n_gen, t_gen = [], 0, 0.0
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        t0 = time.time()
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=sample,
                             temperature=temperature if sample else None,
                             top_p=top_p if sample else None, top_k=0 if sample else None,
                             num_return_sequences=n, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        t_gen += time.time() - t0
        new = gen[:, enc["input_ids"].shape[1]:]
        n_gen += int((new != tok.pad_token_id).sum())
        outs.extend(tok.batch_decode(new, skip_special_tokens=True))
    return outs, n_gen / max(t_gen, 1e-9)


def eval_protocol(model, tok, rows, rag: bool, bs: int):
    prompts = [augment(r["prompt"]) if rag else r["prompt"] for r in rows]
    outs, tps = generate(model, tok, prompts, 320, batch_size=bs)
    per_proto = defaultdict(lambda: [0, 0, 0, 0])
    per_key = defaultdict(lambda: [0, 0])
    valid = 0
    gens = []
    for r, o in zip(rows, outs):
        got = parse_json(o)
        exp = r["expected"]
        ok_all = got is not None
        valid += got is not None
        for k, v in exp.items():
            hit = got is not None and k in got and norm(got[k]) == norm(v)
            per_proto[r["protocol"]][0] += hit
            per_proto[r["protocol"]][1] += 1
            per_key[f"{r['protocol']}.{k}"][0] += hit
            per_key[f"{r['protocol']}.{k}"][1] += 1
            ok_all = ok_all and hit
        per_proto[r["protocol"]][2] += ok_all
        per_proto[r["protocol"]][3] += 1
        gens.append({"id": r.get("flow"), "protocol": r["protocol"], "kind": r["kind"],
                     "rag": rag, "output": o, "expected": exp})
    tot_f = sum(v[0] for v in per_proto.values()) / sum(v[1] for v in per_proto.values())
    tot_e = sum(v[2] for v in per_proto.values()) / sum(v[3] for v in per_proto.values())
    return {
        "field_accuracy": round(tot_f, 4), "exact_match": round(tot_e, 4),
        "json_valid": round(valid / len(rows), 4),
        "by_protocol": {p: {"field_accuracy": round(v[0] / v[1], 4), "exact_match": round(v[2] / v[3], 4),
                            "n": v[3]} for p, v in sorted(per_proto.items())},
        "by_field": {k: round(a / b, 3) for k, (a, b) in sorted(per_key.items())},
        "gen_tokens_per_s_batched": round(tps, 1),
    }, gens


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def eval_java(model, tok, samples: int, bs: int):
    prompts = [t["prompt"] + JAVA_SUFFIX for t in TASKS]
    greedy, tps = generate(model, tok, prompts, 1024, batch_size=bs)
    res = run_many([(t, extract_code(o)) for t, o in zip(TASKS, greedy)])
    out = {"greedy_pass@1": round(sum(r["passed"] for r in res) / len(TASKS), 4),
           "greedy_compile_rate": round(sum(r["compiled"] for r in res) / len(TASKS), 4),
           "greedy_passed_ids": [t["id"] for t, r in zip(TASKS, res) if r["passed"]],
           "gen_tokens_per_s_batched": round(tps, 1)}
    gens = [{"task": t["id"], "mode": "greedy", "output": o, **r} for t, o, r in zip(TASKS, greedy, res)]
    if samples:
        sampled = []
        for t, p in zip(TASKS, prompts):
            o, _ = generate(model, tok, [p], 1024, batch_size=1, sample=True, n=samples)
            sampled.append(o)
        pairs = [(t, extract_code(o)) for t, os_ in zip(TASKS, sampled) for o in os_]
        sres = run_many(pairs)
        counts = [sum(r["passed"] for r in sres[i * samples:(i + 1) * samples]) for i in range(len(TASKS))]
        for k in (1, 5, 10):
            if k <= samples:
                out[f"pass@{k}"] = round(sum(pass_at_k(samples, c, k) for c in counts) / len(TASKS), 4)
        out["samples_per_task"] = samples
        out["sampled_compile_rate"] = round(sum(r["compiled"] for r in sres) / len(sres), 4)
        out["per_task_correct_of_n"] = {t["id"]: c for t, c in zip(TASKS, counts)}
        gens += [{"task": t["id"], "mode": "sample", "output": o, **r}
                 for (t, _), o, r in zip(pairs, [o for os_ in sampled for o in os_], sres)]
    return out, gens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--quant", default="4bit")
    ap.add_argument("--data", default="data")
    ap.add_argument("--skip-java", action="store_true")
    ap.add_argument("--skip-protocol", action="store_true")
    ap.add_argument("--rag", action="store_true", help="also run the retrieval-augmented protocol eval")
    ap.add_argument("--samples", type=int, default=0, help="samples per Java task for pass@k")
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()

    model, tok = load_base(args.quant)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    res = {"name": args.name, "adapter": args.adapter, "quant": args.quant}
    gens = []
    if not args.skip_protocol:
        rows = [json.loads(l) for l in open(Path(args.data) / "eval_protocol.jsonl", encoding="utf-8")]
        res["protocol"], g = eval_protocol(model, tok, rows, rag=False, bs=args.bs)
        gens += g
        print(json.dumps(res["protocol"]["by_protocol"]), res["protocol"]["field_accuracy"], flush=True)
        if args.rag:
            res["protocol_rag"], g = eval_protocol(model, tok, rows, rag=True, bs=args.bs)
            gens += g
            print("rag", res["protocol_rag"]["field_accuracy"], flush=True)
    if not args.skip_java:
        res["java"], g = eval_java(model, tok, args.samples, args.bs)
        gens += g
        print(json.dumps({k: v for k, v in res["java"].items() if "per_task" not in k}), flush=True)
    res["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{args.name}.json").write_text(json.dumps(res, indent=2))
    with open(f"results/{args.name}_gen.jsonl", "w", encoding="utf-8") as f:
        for g in gens:
            f.write(json.dumps(g) + "\n")


if __name__ == "__main__":
    main()
