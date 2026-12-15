
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = ("https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K/resolve/main/"
       "data-oss_instruct-decontaminated.jsonl")
TMP = Path("data/tmp")
JAVA_BLOCK = re.compile(r"```java\s*\n(.*?)```", re.S)
PUBLIC_TYPE = re.compile(r"^\s*public\s+(?:final\s+|abstract\s+)*(?:class|interface|enum|record)\s+(\w+)", re.M)


def stream_java_rows():
    req = urllib.request.Request(URL, headers={"User-Agent": "dataset-script"})
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            row = json.loads(line)
            if row.get("lang") == "java":
                yield row


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def compiles(code: str, javac: str) -> bool:
    m = PUBLIC_TYPE.search(code)
    name = m.group(1) if m else "Main"
    TMP.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="jc_", dir=TMP))
    try:
        (d / f"{name}.java").write_text(code, encoding="utf-8")
        r = subprocess.run([javac, "-nowarn", "-proc:none", "-d", str(d), str(d / f"{name}.java")],
                           capture_output=True, timeout=60)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/java_raw.jsonl")
    ap.add_argument("--javac", default="javac")
    ap.add_argument("--max-problem-chars", type=int, default=2500)
    ap.add_argument("--max-solution-chars", type=int, default=3500)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    stats = {"java_rows": 0, "no_single_java_block": 0, "too_long": 0, "duplicate": 0}
    seen_exact, seen_near = set(), set()
    candidates = []
    for row in stream_java_rows():
        stats["java_rows"] += 1
        blocks = JAVA_BLOCK.findall(row["solution"])
        if len(blocks) != 1:
            stats["no_single_java_block"] += 1
            continue
        if len(row["problem"]) > args.max_problem_chars or len(row["solution"]) > args.max_solution_chars:
            stats["too_long"] += 1
            continue
        n = norm(row["problem"])
        h_exact = hashlib.sha1(n.encode()).hexdigest()
        h_near = hashlib.sha1(n[:300].encode()).hexdigest()
        if h_exact in seen_exact or h_near in seen_near:
            stats["duplicate"] += 1
            continue
        seen_exact.add(h_exact)
        seen_near.add(h_near)
        candidates.append({"problem": row["problem"], "solution": row["solution"],
                           "code": blocks[0], "source_index": row.get("index")})
    print(json.dumps(stats))

    with ThreadPoolExecutor(args.workers) as ex:
        ok = list(ex.map(lambda r: compiles(r["code"], args.javac), candidates))
    kept = [r for r, good in zip(candidates, ok) if good]
    stats["after_dedupe"] = len(candidates)
    stats["compile_ok"] = len(kept)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    Path(args.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
