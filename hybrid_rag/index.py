"""Build, persist and inspect both retrieval indexes."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .documents import Chunk, chunk_documents, corpus_fingerprint, load_documents
from .embeddings import SentenceEncoder
from .lexical import BM25, tokenize

# v4 no longer merges an all-caps word and a number ("WEEK 8") into one term;
# v3 indexes of custom documents may contain such terms. v3 stores each policy
# code once; v2 indexes may also contain split code parts.
INDEX_SCHEMA_VERSION = 4


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_score: float
    cosine_score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None

    def to_dict(self):
        return asdict(self)


def reciprocal_rank_fusion(rankings, weights, k=60):
    """Ranks start at one. An absent result contributes zero, never a fake rank."""
    if k < 1 or len(rankings) != len(weights):
        raise ValueError("Invalid fusion parameters.")
    scores = {}
    for ranking, weight in zip(rankings, weights):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Fusion weights must be finite and nonnegative.")
        if weight == 0:
            continue
        for rank, index in enumerate(dict.fromkeys(ranking), start=1):
            scores[index] = scores.get(index, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class HybridIndex:
    def __init__(self, chunks, vectors, lexical, encoder, manifest):
        self.chunks, self.vectors, self.lexical = chunks, vectors, lexical
        self.encoder, self.manifest = encoder, manifest

    @classmethod
    def build(cls, data_dir: Path, index_dir: Path, chunk_size=160, overlap=32, encoder=None):
        documents = load_documents(data_dir)
        encoder = encoder or SentenceEncoder()
        chunks = chunk_documents(documents, encoder.tokenizer, encoder.max_sequence_length, chunk_size, overlap)
        vectors = encoder.documents([chunk.search_text for chunk in chunks])
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or not np.isfinite(vectors).all():
            raise ValueError("Embedding model returned invalid vectors.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("Embedding model returned an empty vector.")
        vectors = (vectors / norms).astype(np.float32)
        lexical = BM25.build([chunk.search_text for chunk in chunks])
        manifest = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_id": encoder.model_id, "model_revision": encoder.revision,
            "dimensions": vectors.shape[1], "max_sequence_length": encoder.max_sequence_length,
            "chunk_size": chunk_size, "overlap": overlap,
            "document_count": len(documents), "chunk_count": len(chunks),
            "corpus_fingerprint": corpus_fingerprint(documents),
            "sources": [doc.source for doc in documents],
        }
        index_dir.mkdir(parents=True, exist_ok=True)
        # Write the completion manifest last; checksums detect interrupted rebuilds.
        with tempfile.TemporaryDirectory(dir=index_dir.parent) as temporary:
            staging = Path(temporary)
            (staging / "chunks.json").write_text(json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=2), encoding="utf-8")
            (staging / "lexical.json").write_text(json.dumps(lexical.to_dict(), ensure_ascii=False), encoding="utf-8")
            np.save(staging / "vectors.npy", vectors, allow_pickle=False)
            manifest["checksums"] = {name: sha256((staging / name).read_bytes()).hexdigest()
                                     for name in ("chunks.json", "lexical.json", "vectors.npy")}
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            for name in (*manifest["checksums"], "manifest.json"):
                os.replace(staging / name, index_dir / name)
        return cls(chunks, vectors, lexical, encoder, manifest)

    @classmethod
    def load(cls, index_dir: Path, data_dir: Path | None = None, encoder=None):
        try:
            manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
            if manifest["schema_version"] != INDEX_SCHEMA_VERSION:
                raise ValueError("Unsupported index version; rebuild the index with 'python -m hybrid_rag index'.")
            for name in ("chunks.json", "lexical.json", "vectors.npy"):
                if sha256((index_dir / name).read_bytes()).hexdigest() != manifest["checksums"][name]:
                    raise ValueError("Index checksum mismatch; rebuild the index.")
            if data_dir is not None and corpus_fingerprint(load_documents(data_dir)) != manifest["corpus_fingerprint"]:
                raise ValueError("Documents changed since indexing. Run the index command again.")
            chunks = [Chunk(**item) for item in json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))]
            lexical = BM25(**json.loads((index_dir / "lexical.json").read_text(encoding="utf-8")))
            vectors = np.load(index_dir / "vectors.npy", allow_pickle=False)
            if vectors.shape != (len(chunks), manifest["dimensions"]) or len(lexical.lengths) != len(chunks):
                raise ValueError("Index dimensions do not match; rebuild the index.")
            if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
                raise ValueError("Stored embeddings are not normalized finite vectors; rebuild.")
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Index missing or invalid at {index_dir}. Run the index command.") from error
        encoder = encoder or SentenceEncoder(manifest["model_id"], manifest["model_revision"])
        if encoder.model_id != manifest["model_id"] or encoder.revision != manifest["model_revision"]:
            raise ValueError("Query encoder does not match the saved index.")
        return cls(chunks, vectors, lexical, encoder, manifest)

    def search(self, question, top_k=4, candidate_k=10, dense_weight=0.5):
        if not question.strip():
            raise ValueError("Enter a nonempty question.")
        if not 1 <= top_k <= candidate_k or not math.isfinite(dense_weight) or not 0 <= dense_weight <= 1:
            raise ValueError("Require 1 <= top_k <= candidate_k and 0 <= dense_weight <= 1.")
        if not tokenize(question):
            return {"bm25": [], "dense": [], "hybrid": []}
        query_vector = self.encoder.query(question)
        norm = np.linalg.norm(query_vector)
        if not np.isfinite(query_vector).all() or norm == 0:
            raise ValueError("Query encoder returned an invalid vector.")
        bm25_scores = self.lexical.scores(question)
        cosine_scores = self.vectors @ (query_vector / norm)
        lexical_ranking = sorted((i for i, s in enumerate(bm25_scores) if s > 0),
                                 key=lambda i: (-bm25_scores[i], i))[:candidate_k]
        dense_ranking = sorted((i for i, s in enumerate(cosine_scores) if s > 0),
                               key=lambda i: (-float(cosine_scores[i]), i))[:candidate_k]
        lexical_ranks = {i: rank for rank, i in enumerate(lexical_ranking, 1)}
        dense_ranks = {i: rank for rank, i in enumerate(dense_ranking, 1)}

        def hit(index, score):
            return Hit(self.chunks[index], float(score), float(bm25_scores[index]),
                       float(cosine_scores[index]), lexical_ranks.get(index), dense_ranks.get(index))

        fused = reciprocal_rank_fusion([lexical_ranking, dense_ranking], [1 - dense_weight, dense_weight])
        return {
            "bm25": [hit(i, bm25_scores[i]) for i in lexical_ranking[:top_k]],
            "dense": [hit(i, cosine_scores[i]) for i in dense_ranking[:top_k]],
            "hybrid": [hit(i, score) for i, score in fused[:top_k]],
        }
