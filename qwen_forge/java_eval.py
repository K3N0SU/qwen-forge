
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .java_tasks import TASKS

BLOCK = re.compile(r"```(?:java|Java)?\s*\n(.*?)```", re.S)
TMP = Path("data/tmp")

HARNESS = """public class TestHarness_ {
    static int fails = 0;
    static void check(boolean ok) { if (!ok) fails++; }
    public static void main(String[] args) {
        try {
            %s
        } catch (Throwable t) {
            fails++;
            System.out.println("EXCEPTION " + t);
        }
        System.out.println(fails == 0 ? "PASS" : "FAIL " + fails);
    }
}
"""


def extract_code(text: str) -> str | None:
    blocks = BLOCK.findall(text)
    if not blocks:
        return text if "class Solution" in text else None
    for b in blocks:
        if re.search(r"\bclass\s+Solution\b", b):
            return b
    return blocks[0]


def run_task(task: dict, code: str | None, javac="javac", java="java", timeout=20) -> dict:
    if code is None:
        return {"compiled": False, "passed": False, "error": "no code block"}
    code = re.sub(r"^\s*package\s+[\w.]+;", "", code, flags=re.M)
    TMP.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="je_", dir=TMP))
    try:
        (d / "Solution.java").write_text(code, encoding="utf-8")
        (d / "TestHarness_.java").write_text(HARNESS % task["test"], encoding="utf-8")
        r = subprocess.run([javac, "-nowarn", "-proc:none", "-d", str(d / "out"),
                            str(d / "Solution.java"), str(d / "TestHarness_.java")],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return {"compiled": False, "passed": False, "error": r.stderr[-600:]}
        try:
            r = subprocess.run([java, "-Xss8m", "-cp", str(d / "out"), "TestHarness_"],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"compiled": True, "passed": False, "error": "timeout"}
        out = r.stdout.strip().splitlines()
        passed = bool(out) and out[-1] == "PASS"
        return {"compiled": True, "passed": passed, "error": None if passed else (r.stdout + r.stderr)[-600:]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_many(pairs, workers=12):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda p: run_task(*p), pairs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-refs", action="store_true")
    args = ap.parse_args()
    if args.check_refs:
        res = run_many([(t, t["reference"]) for t in TASKS])
        bad = [(t["id"], r["error"]) for t, r in zip(TASKS, res) if not r["passed"]]
        print(f"{len(TASKS) - len(bad)}/{len(TASKS)} reference solutions pass")
        for b in bad:
            print(b)
        wrong = run_task(TASKS[0], "class Solution { public static String rle(String s){ return s; } }")
        print("wrong solution rejected:", not wrong["passed"])


if __name__ == "__main__":
    main()
