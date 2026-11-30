"""Command-line demonstration of each stage of the Hybrid RAG pipeline."""

import argparse
import json
from pathlib import Path
import sys

from .environment import load_project_env
from .evaluation import evaluate
from .generation import DEFAULT_MODEL, answer_question
from .index import HybridIndex

ROOT = Path(__file__).resolve().parent.parent


def parser():
    result = argparse.ArgumentParser(description="University handbook Hybrid RAG")
    commands = result.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=ROOT / "data/documents")
    common.add_argument("--index-dir", type=Path, default=ROOT / "storage/index")
    common.add_argument("--output", type=Path, help="Also save the complete JSON result to this file")
    build = commands.add_parser("index", parents=[common], help="Process documents and build both indexes")
    build.add_argument("--chunk-size", type=int, default=160)
    build.add_argument("--overlap", type=int, default=32)
    commands.add_parser("inspect", parents=[common], help="Show index metadata and processed chunks")
    for name in ("search", "ask"):
        command = commands.add_parser(name, parents=[common])
        command.add_argument("question")
        if name == "search":
            command.add_argument("--mode", choices=["all", "bm25", "dense", "hybrid"], default="all",
                                 help="Ranking to display; 'all' compares the three side by side")
        else:
            command.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid",
                                 help="Ranking whose excerpts are sent to the answer step")
        command.add_argument("--top-k", type=int, default=4)
        command.add_argument("--candidate-k", type=int, default=10)
        command.add_argument("--dense-weight", type=float, default=0.5)
        command.add_argument("--json", action="store_true", help="Print full results as JSON")
        if name == "ask":
            command.add_argument("--generator", choices=["openai", "extractive"], default="openai")
            command.add_argument("--model", help=f"OpenAI model name; defaults to OPENAI_MODEL or {DEFAULT_MODEL}")
            command.add_argument("--min-similarity", type=float, default=0.30)
            command.add_argument("--show-prompt", action="store_true")
    comparison = commands.add_parser("evaluate", parents=[common], help="Compare retrieval methods on labeled questions")
    comparison.add_argument("--questions", type=Path, default=ROOT / "data/evaluation.json")
    comparison.add_argument("--top-k", type=int, default=3)
    comparison.add_argument("--candidate-k", type=int, default=10)
    comparison.add_argument("--min-similarity", type=float, default=0.30)
    return result


def run(args):
    load_project_env()
    if args.command == "index":
        index = HybridIndex.build(args.data_dir, args.index_dir, args.chunk_size, args.overlap)
        return index.manifest, json.dumps(index.manifest, indent=2)
    index = HybridIndex.load(args.index_dir, data_dir=args.data_dir)
    if args.command == "inspect":
        payload = {"manifest": index.manifest, "sample_chunks": [c.to_dict() for c in index.chunks[:3]]}
        return payload, json.dumps(payload, indent=2)
    if args.command == "evaluate":
        report = evaluate(index, args.questions, args.top_k, args.candidate_k, args.min_similarity)
        return report, json.dumps(report, indent=2)
    rankings = index.search(args.question, args.top_k, args.candidate_k, args.dense_weight)
    if args.command == "search" and args.mode != "all":
        rankings = {args.mode: rankings[args.mode]}
    payload = {"question": args.question, "mode": args.mode,
               "rankings": {mode: [hit.to_dict() for hit in hits] for mode, hits in rankings.items()}}
    lines = [f"Question: {args.question}"]
    if args.command == "ask":
        answer = answer_question(args.question, rankings[args.mode], args.generator,
                                 args.min_similarity, args.model)
        payload["answer"] = answer.to_dict()
        lines.extend([f"Generator: {args.generator}", "", answer.text, ""])
        if answer.abstained:
            who = "the LLM found no answer in the excerpts" if answer.abstained_by == "model" \
                else "the relevance gate stopped the question before any LLM call"
            lines.append(f"Abstained: {who}.")
        if answer.gate_passed_by:
            lines.append(f"Relevance gate: passed by {answer.gate_passed_by}")
        lines.append("Sources:" if answer.sources else "Sources: none")
        lines.extend(f"[{s['label']}] {s['source']} > {s['section']} ({s['chunk_id']})" for s in answer.sources)
        if answer.warning:
            lines.append(f"Warning: {answer.warning}")
        if args.show_prompt:
            lines.extend(["", "Exact LLM messages:", json.dumps(answer.messages, indent=2)])
    heading = "Retrieval comparison" if len(rankings) > 1 else "Retrieval"
    lines.append(f"\n{heading} (fusion scores are based on ranks, not probabilities):")
    for mode, hits in rankings.items():
        lines.append(f"\n{mode.upper()}")
        if not hits:
            lines.append("  (no candidates)")
        for rank, hit in enumerate(hits, 1):
            lines.append(f"  {rank}. {hit.chunk.source} > {hit.chunk.section}\n"
                         f"     score={hit.score:.5f}; BM25={hit.bm25_score:.3f}; cosine={hit.cosine_score:.3f}; "
                         f"branch ranks=({hit.bm25_rank}, {hit.dense_rank})\n"
                         f"     {hit.chunk.text[:170].replace(chr(10), ' ')}...")
    return payload, json.dumps(payload, indent=2, ensure_ascii=False) if args.json else "\n".join(lines)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        payload, display = run(args)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(display)
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
