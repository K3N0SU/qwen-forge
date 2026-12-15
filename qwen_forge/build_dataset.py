
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .packets import decode_pcap
from .protocol_data import build_examples

PROTOCOLS = ["http", "dns", "mqtt", "tls"]


def h(x) -> int:
    return int(hashlib.sha1(repr(x).encode()).hexdigest(), 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcaps", default="data/pcaps")
    ap.add_argument("--java", default="data/java_raw.jsonl")
    ap.add_argument("--out", default="data")
    ap.add_argument("--eval-flow-pct", type=int, default=12)
    ap.add_argument("--train-per-protocol", type=int, default=650)
    ap.add_argument("--eval-per-protocol", type=int, default=60)
    ap.add_argument("--java-train", type=int, default=2200)
    ap.add_argument("--java-eval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    stats = {"packets": {}, "train": Counter(), "eval_protocol": Counter()}

    train, eval_proto = [], []
    seen_prompts = set()
    for proto in PROTOCOLS:
        decoded = decode_pcap(str(Path(args.pcaps) / f"{proto}.pcap"), proto)
        stats["packets"][proto] = len(decoded)
        tr, ev = [], defaultdict(list)
        for frame, d in decoded:
            is_eval = h(d.flow) % 100 < args.eval_flow_pct
            task = "extract" if (is_eval or rng.random() < 0.6) else "explain"
            ex = build_examples(frame, d, rng, task)
            if ex is None or ex["prompt"] in seen_prompts:
                continue
            seen_prompts.add(ex["prompt"])
            ex["flow"] = h(d.flow) % 10**12
            (ev[d.kind] if is_eval else tr).append(ex)
        rng.shuffle(tr)
        train.extend(tr[:args.train_per_protocol])
        kinds = sorted(ev)
        for lst in ev.values():
            rng.shuffle(lst)
        picked, i = [], 0
        while len(picked) < args.eval_per_protocol and any(i < len(ev[k]) for k in kinds):
            for k in kinds:
                if i < len(ev[k]) and len(picked) < args.eval_per_protocol:
                    picked.append(ev[k][i])
            i += 1
        eval_proto.extend(picked)

    for ex in train:
        stats["train"][f"protocol_{ex['protocol']}_{ex['task']}"] += 1
    for ex in eval_proto:
        stats["eval_protocol"][ex["protocol"]] += 1

    java = [json.loads(l) for l in open(args.java, encoding="utf-8")]
    rng.shuffle(java)
    java_eval = java[:args.java_eval]
    java_train = java[args.java_eval:args.java_eval + args.java_train]
    for r in java_train:
        train.append({"task": "java", "protocol": None, "prompt": r["problem"], "answer": r["solution"]})
    stats["train"]["java"] = len(java_train)
    rng.shuffle(train)

    def dump(name, rows):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    dump("train.jsonl", train)
    dump("eval_protocol.jsonl", eval_proto)
    dump("eval_java_loss.jsonl", [{"task": "java", "prompt": r["problem"], "answer": r["solution"]}
                                  for r in java_eval])
    stats["train_total"] = len(train)
    stats["eval_protocol_total"] = len(eval_proto)
    stats["eval_java_loss_total"] = len(java_eval)
    stats["train_flows"] = len({e.get("flow") for e in train if e.get("flow")})
    stats["eval_flows"] = len({e["flow"] for e in eval_proto})
    overlap = {e.get("flow") for e in train if e.get("flow")} & {e["flow"] for e in eval_proto}
    stats["train_eval_flow_overlap"] = len(overlap)
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
