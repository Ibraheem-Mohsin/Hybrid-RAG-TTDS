"""Actual neural sentence embeddings; no TF-IDF substitution."""

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


class SentenceEncoder:
    def __init__(self, model_id=MODEL_ID, revision=MODEL_REVISION):
        from sentence_transformers import SentenceTransformer
        self.model_id, self.revision = model_id, revision
        # CPU makes execution portable across machines without requiring a GPU.
        self.model = SentenceTransformer(model_id, revision=revision, device="cpu")
        self.tokenizer = self.model.tokenizer
        self.max_sequence_length = self.model.max_seq_length

    def documents(self, texts):
        return np.asarray(self.model.encode_document(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False,
            convert_to_numpy=True), dtype=np.float32)

    def query(self, text):
        if len(self.tokenizer.encode(text)) > self.max_sequence_length:
            raise ValueError(f"Question exceeds the encoder's {self.max_sequence_length}-token limit. Shorten it.")
        return np.asarray(self.model.encode_query(
            [text], normalize_embeddings=True, show_progress_bar=False,
            convert_to_numpy=True)[0], dtype=np.float32)
