"""Text embeddings that run locally, so document text never leaves the machine."""

import hashlib
import io
import re
import tarfile
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
import onnxruntime
from numpy.typing import NDArray
from tokenizers import Padding, Tokenizer, Truncation

MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> Vectors:
        """Return one unit-length row per text."""
        ...


def normalise(vectors: Vectors) -> Vectors:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit: Vectors = (vectors / np.maximum(norms, 1e-12)).astype(np.float32)
    return unit


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 on ONNX Runtime (384 dimensions, CPU)."""

    name = "all-MiniLM-L6-v2"
    batch_size = 32

    def __init__(self, model_dir: Path) -> None:
        if not (model_dir / "model.onnx").exists():
            raise FileNotFoundError(
                f"No model in {model_dir}. Run `facility-rag fetch-model` first."
            )
        self._tokenizer = Tokenizer.from_file(model_dir / "tokenizer.json").compile()
        self._session = onnxruntime.InferenceSession(
            str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def embed(self, texts: list[str]) -> Vectors:
        batches = [
            self._embed_batch(texts[start : start + self.batch_size])
            for start in range(0, len(texts), self.batch_size)
        ]
        return np.concatenate(batches) if batches else np.empty((0, 384), dtype=np.float32)

    def _embed_batch(self, texts: list[str]) -> Vectors:
        encoded = self._tokenizer.encode_batch(
            texts, padding=Padding(), truncation=Truncation(max_length=256)
        )
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        hidden = self._session.run(
            None,
            {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
        )[0]
        weights = mask[..., None].astype(np.float32)
        return normalise((hidden * weights).sum(axis=1) / weights.sum(axis=1))


class HashingEmbedder:
    """Word-overlap vectors with no model file. For tests; it does not understand meaning."""

    name = "hashing-512"

    def embed(self, texts: list[str]) -> Vectors:
        vectors = np.zeros((len(texts), 512), dtype=np.float32)
        for row, text in enumerate(texts):
            # Words under four letters are mostly "the" and "for".
            for word in re.findall(r"\w{4,}|\d+", text.lower()):
                digest = hashlib.sha256(word.encode()).digest()
                vectors[row, int.from_bytes(digest[:4], "big") % 512] += 1
        return normalise(vectors)


def fetch_model(model_dir: Path) -> None:
    """Download the model, check its hash, and unpack it."""
    if (model_dir / "model.onnx").exists():
        return
    response = httpx.get(MODEL_URL, timeout=300, follow_redirects=True).raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != MODEL_SHA256:
        raise ValueError("The downloaded model does not match the expected SHA-256")
    model_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
        for name in ("tokenizer.json", "model.onnx"):
            member = archive.extractfile(f"onnx/{name}")
            if member is None:
                raise ValueError(f"{name} is missing from the model archive")
            (model_dir / name).write_bytes(member.read())
