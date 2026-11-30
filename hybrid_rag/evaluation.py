"""Small document-level retrieval comparison, with separately scored negatives."""

import json
from pathlib import Path

from .generation import relevance_gate


def evaluate(index, questions_path: Path, top_k=3, candidate_k=10, min_similarity=0.30):
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    positive = [q for q in questions if q["expected_sources"]]
    if not positive:
        raise ValueError("Evaluation requires at least one answerable question.")
    totals = {mode: {"hit_at_k": 0.0, "recall_at_k": 0.0, "mrr_at_k": 0.0}
              for mode in ("bm25", "dense", "hybrid")}
    details, negatives, false_abstentions = [], [], []
    for item in questions:
        rankings = index.search(item["question"], top_k=top_k, candidate_k=candidate_k)
        row = {"id": item["id"], "question": item["question"], "expected_sources": item["expected_sources"], "rankings": {}}
        for mode, hits in rankings.items():
            # Metrics operate at document level, so multiple chunks do not count twice.
            sources = list(dict.fromkeys(hit.chunk.source for hit in hits))
            row["rankings"][mode] = sources
            expected = set(item["expected_sources"])
            if expected:
                matches = expected & set(sources)
                totals[mode]["hit_at_k"] += bool(matches)
                totals[mode]["recall_at_k"] += len(matches) / len(expected)
                totals[mode]["mrr_at_k"] += next((1 / rank for rank, source in enumerate(sources, 1) if source in expected), 0)
        details.append(row)
        # The answer step's relevance gate, applied to the hybrid excerpts.
        hits = rankings["hybrid"]
        gate = relevance_gate(item["question"], hits, min_similarity)
        check = {"id": item["id"], "question": item["question"],
                 "max_retrieved_cosine": max((hit.cosine_score for hit in hits), default=-1),
                 "gate_abstained": gate is None, "gate_passed_by": gate}
        if not item["expected_sources"]:
            negatives.append(check)
        elif gate is None:
            false_abstentions.append(check)
    return {"top_k_chunks": top_k, "candidate_k": candidate_k, "positive_questions": len(positive),
            "metrics": {mode: {name: round(value / len(positive), 4) for name, value in scores.items()}
                        for mode, scores in totals.items()},
            "negative_gate_checks": negatives,
            # Answerable questions the gate would stop before any answer is generated.
            "positive_gate_abstentions": false_abstentions, "details": details,
            "note": "Toy document-level retrieval benchmark. This does not measure generated-answer accuracy or establish universal hybrid superiority."}
