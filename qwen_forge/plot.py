
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--png", default="docs/loss_curve.png")
    args = ap.parse_args()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, run in enumerate(args.runs):
        recs = [json.loads(l) for l in open(Path(run) / "log.jsonl")]
        tr = [(r["step"], r["loss"]) for r in recs if "loss" in r and "eval_loss" not in r]
        ev = [(r["step"], r["eval_loss"]) for r in recs if "eval_loss" in r]
        name = Path(run).name
        ax.plot(*zip(*tr), lw=0.8, alpha=0.6, color=f"C{i}", label=f"{name} train")
        if ev:
            ax.plot(*zip(*ev), "o-", ms=4, color=f"C{i}", label=f"{name} held-out")
    ax.set_xlabel("optimizer step (8 sequences each)")
    ax.set_ylabel("cross-entropy on answer tokens")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    ax.set_title("QLoRA fine-tuning of Qwen3-4B-Instruct-2507")
    fig.tight_layout()
    fig.savefig(args.png, dpi=120)
    print("wrote", args.png)


if __name__ == "__main__":
    main()
