import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="data/dataset_stats.json")
    ap.add_argument("--crosscheck", default="docs/tshark_crosscheck.json")
    ap.add_argument("--png", default="docs/dataset.png")
    args = ap.parse_args()
    stats = json.load(open(args.stats, encoding="utf-8"))
    cross = json.load(open(args.crosscheck, encoding="utf-8"))
    protos = ["http", "dns", "mqtt", "tls"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    names = [p.upper() for p in protos] + ["Java"]
    extract = [stats["train"][f"protocol_{p}_extract"] for p in protos] + [0]
    explain = [stats["train"][f"protocol_{p}_explain"] for p in protos] + [0]
    java = [0] * len(protos) + [stats["train"]["java"]]
    a.bar(names, extract, color="#4c78a8", label="extract fields as JSON")
    a.bar(names, explain, bottom=extract, color="#9ecae9", label="explain the frame")
    a.bar(names, java, color="#f58518", label="write Java (compiles with javac)")
    for i, n in enumerate(names):
        tot = extract[i] + explain[i] + java[i]
        a.text(i, tot + 15, str(tot), ha="center", fontsize=9)
    a.set_title(f"Training examples ({stats['train_total']:,})")
    a.set_ylabel("examples")
    a.legend(fontsize=8, loc="upper left")
    a.grid(axis="y", alpha=0.3)

    labels, checked = [], []
    for p in protos:
        for field, frac in cross[p].items():
            ok, n = (int(x) for x in frac.split("/"))
            labels.append(f"{p.upper()} {field}")
            checked.append((ok, n))
    y = range(len(labels))
    b.barh(list(y), [n for _, n in checked], color="#d9d9d9", label="fields checked")
    b.barh(list(y), [ok for ok, _ in checked], color="#54a24b", height=0.5, label="decoder agrees with tshark")
    for i, (ok, n) in enumerate(checked):
        b.text(n + 20, i, f"{ok}/{n}", va="center", fontsize=8)
    b.set_yticks(list(y), labels, fontsize=8)
    b.invert_yaxis()
    b.set_xlim(0, max(n for _, n in checked) * 1.2)
    b.set_title("Labels checked against tshark")
    b.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.png, dpi=130)
    print("wrote", args.png)


if __name__ == "__main__":
    main()
