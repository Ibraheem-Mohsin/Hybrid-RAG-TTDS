"""Regenerate every saved example artifact and the DEMO.md figures in one run.

Run from the repository root after installing the project. The script needs the
embedding model (downloaded on first use) but no OpenAI API key:

    python scripts/regenerate_examples.py            # artifacts, figures and tests
    python scripts/regenerate_examples.py --skip-tests

It rebuilds storage/index, then writes examples/index.actual.json,
evaluation.actual.json, answer.extractive.actual.json and
answer.negative.actual.json from that index, rewrites the generated blocks in
examples/DEMO.md from those files, and (unless --skip-tests) runs the full test
suite including the real-encoder tests and writes verification.actual.json.
Everything comes from the same run, so the files and the guide cannot disagree.
"""

import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hybrid_rag import __version__, cli  # noqa: E402

EXAMPLES = ROOT / "examples"
DEMO = EXAMPLES / "DEMO.md"
INDEX = ROOT / "storage/index"
DEPENDENCIES = ["numpy", "sentence-transformers", "transformers", "torch", "scipy",
                "scikit-learn", "streamlit", "pytest"]


def run_cli(*argv):
    print(f"\n$ python -m hybrid_rag {' '.join(argv)}", flush=True)
    if cli.main(list(argv)) != 0:
        raise SystemExit(f"Command failed: {' '.join(argv)}")


def replace_block(text, name, body):
    pattern = re.compile(rf"(<!-- generated:{name}:start -->\n).*?(\n<!-- generated:{name}:end -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"DEMO.md is missing the generated:{name} markers.")
    return pattern.sub(lambda m: m.group(1) + body + m.group(2), text)


def best(metrics, name):
    top = max(scores[name] for scores in metrics.values())
    return [mode for mode, scores in metrics.items() if scores[name] == top]


TABLE_LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid"}


def names(modes):
    return " and ".join("BM25" if mode == "bm25" else mode for mode in modes)


def update_demo():
    manifest = json.loads((EXAMPLES / "index.actual.json").read_text(encoding="utf-8"))
    chunks = json.loads((INDEX / "chunks.json").read_text(encoding="utf-8"))
    report = json.loads((EXAMPLES / "evaluation.actual.json").read_text(encoding="utf-8"))
    k = report["top_k_chunks"]

    windows = ("Each section of the bundled collection fits in one window at the default chunk size."
               if all(chunk["token_start"] == 0 for chunk in chunks)
               else "Some sections of the bundled collection span several overlapping windows.")
    index_block = (f"The actual included run produced **{manifest['chunk_count']} chunks and "
                   f"{manifest['dimensions']}-dimensional vectors**.\n{windows}")

    metrics = report["metrics"]
    negatives = report["negative_gate_checks"]
    stopped = sum(check["gate_abstained"] for check in negatives)
    wrongly = report["positive_gate_abstentions"]
    rows = "\n".join(f"| {TABLE_LABELS[mode]} | {s['hit_at_k']:.4f} | "
                     f"{s['recall_at_k']:.4f} | {s['mrr_at_k']:.4f} |"
                     for mode, s in metrics.items())
    gate = f"The relevance gate stopped {stopped} of {len(negatives)} negative questions"
    gate += (" and none of the answerable questions." if not wrongly else
             f"; it would also stop {len(wrongly)} answerable question(s): "
             + ", ".join(check["id"] for check in wrongly) + ".")
    evaluation_block = (
        f"The actual saved evaluation uses {report['positive_questions']} answerable questions, "
        f"{len(negatives)} negative questions,\n{k} retrieved chunks, {report['candidate_k']} candidates "
        "per branch, equal fusion weights, and\nthe pinned MiniLM embedding model.\n\n"
        f"| Retrieval method | Hit@{k} | Document Recall@{k} | Document MRR@{k} |\n"
        "| --- | ---: | ---: | ---: |\n"
        f"{rows}\n\n"
        f"{gate}\nHighest MRR@{k} in this run: {names(best(metrics, 'mrr_at_k'))}. "
        f"Highest Recall@{k}: {names(best(metrics, 'recall_at_k'))}.")

    text = DEMO.read_text(encoding="utf-8")
    text = replace_block(text, "index", index_block)
    text = replace_block(text, "evaluation", evaluation_block)
    DEMO.write_text(text, encoding="utf-8")
    print(f"\nUpdated generated figures in {DEMO.relative_to(ROOT)}")


TEST_COMMAND = ["-m", "pytest", "-q", "-p", "no:cacheprovider"]


def run_tests():
    command = [sys.executable, *TEST_COMMAND]
    print(f"\n$ RUN_INTEGRATION=1 python {' '.join(TEST_COMMAND)}", flush=True)
    result = subprocess.run(command, cwd=ROOT, env={**os.environ, "RUN_INTEGRATION": "1"},
                            capture_output=True, text=True)
    print(result.stdout[-2000:], result.stderr[-2000:], sep="")
    summary = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    counts = {name: int(n) for n, name in re.findall(r"(\d+) (passed|failed|skipped|errors?)", summary)}
    if result.returncode != 0:
        raise SystemExit("Tests failed; verification.actual.json was not updated.")
    return counts


def write_verification(counts):
    path = EXAMPLES / "verification.actual.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    versions = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    manifest = json.loads((EXAMPLES / "index.actual.json").read_text(encoding="utf-8"))
    record = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_version": __version__,
        "index_schema_version": manifest["schema_version"],
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "dependencies": versions,
        "tests": {
            "command": "RUN_INTEGRATION=1 python " + " ".join(TEST_COMMAND),
            "passed": counts.get("passed", 0),
            "failed": counts.get("failed", 0),
            "skipped": counts.get("skipped", 0),
            "api_tests": "Mocked HTTP; no paid API requests made.",
        },
        "interactive_smoke_checks": "Not re-run by this script; check the Streamlit app manually.",
        "regenerated_by": "scripts/regenerate_examples.py",
    }
    for key in ("api_generation", "limits"):
        if key in previous:
            record[key] = previous[key]
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-tests", action="store_true",
                        help="Do not run the test suite or rewrite verification.actual.json")
    args = parser.parse_args()
    os.chdir(ROOT)

    run_cli("index", "--output", str(EXAMPLES / "index.actual.json"))
    run_cli("evaluate", "--output", str(EXAMPLES / "evaluation.actual.json"))
    run_cli("ask", "What are the CS-301 prerequisites?", "--generator", "extractive",
            "--output", str(EXAMPLES / "answer.extractive.actual.json"))
    # The default OpenAI generator: the relevance gate must stop this question
    # before any API call, so no key is needed. If it no longer does, this fails.
    run_cli("ask", "Who won the 2022 FIFA World Cup?",
            "--output", str(EXAMPLES / "answer.negative.actual.json"))
    negative = json.loads((EXAMPLES / "answer.negative.actual.json").read_text(encoding="utf-8"))
    if negative["answer"]["abstained_by"] != "relevance_gate":
        raise SystemExit("The negative example was not stopped by the relevance gate.")

    update_demo()
    if not args.skip_tests:
        write_verification(run_tests())
    print("\nDone. Review the changes in examples/ before committing.")


if __name__ == "__main__":
    main()
