"""
Shared sentence embedder (all-MiniLM-L6-v2, ONNX).

One embedder per model file is shared by everything that embeds text: the
conversation search index and per-turn memory recall. Loading the ONNX
session takes a moment and a few tens of MB, so it happens once.

The model and tokenizer download on first use if they're missing.
"""

import os
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_URL = "https://huggingface.co/onnx-models/all-MiniLM-L6-v2-onnx/resolve/main/model.onnx"
TOKENIZER_URL = "https://huggingface.co/onnx-models/all-MiniLM-L6-v2-onnx/resolve/main/tokenizer.json"

# The model's position limit; longer text is cut rather than failing
MAX_TOKENS = 512


class Embedder:
    """
    Embeds text into L2-normalised 384-d vectors with an ONNX model.

    Lazily loads the model on first use (or on load()). Thread-safe: the
    engine embeds a user turn on the turn worker while sleep may be
    embedding memories, and onnxruntime sessions can be shared.
    """

    def __init__(self, model_path: str, tokenizer_path: str):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.model_name = MODEL_NAME
        self._session = None
        self._tokenizer = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def _download(self, url: str, path: str, what: str):
        print(f"📥 Downloading {what} to {path}...")
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        try:
            import urllib.request
            urllib.request.urlretrieve(url, path)
            print(f"✅ Downloaded {what}")
        except Exception as e:
            raise RuntimeError(f"Failed to download {what}: {e}")

    def load(self):
        """Load the model and tokenizer now, downloading them if necessary."""
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort
            from tokenizers import Tokenizer

            if not os.path.exists(self.model_path):
                self._download(MODEL_URL, self.model_path, "embedding model")
            if not os.path.exists(self.tokenizer_path):
                self._download(TOKENIZER_URL, self.tokenizer_path, "tokenizer")

            try:
                session = ort.InferenceSession(self.model_path, providers=['CPUExecutionProvider'])
                tokenizer = Tokenizer.from_file(self.tokenizer_path)
                tokenizer.no_padding()
                tokenizer.enable_truncation(MAX_TOKENS)
            except Exception as e:
                raise RuntimeError(f"Failed to load embedding model from {self.model_path}: {e}")
            self._tokenizer = tokenizer
            self._session = session
            print(f"🔍 Loaded embedding model: {self.model_path}")

    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Embed texts one at a time (no padding needed).

        Returns:
            float32 array of shape (len(texts), 384); rows are L2-normalised
        """
        self.load()
        vectors = []
        for text in texts:
            enc = self._tokenizer.encode(text or "")
            ids = np.array([enc.ids], dtype=np.int64)
            mask = np.array([enc.attention_mask], dtype=np.int64)
            type_ids = np.zeros_like(ids)
            outputs = self._session.run(None, {
                'input_ids': ids,
                'attention_mask': mask,
                'token_type_ids': type_ids,
            })
            # outputs[1] is the sentence embedding, already L2-normalised
            vectors.append(outputs[1][0])
        if not vectors:
            return np.zeros((0, 384), dtype=np.float32)
        return np.array(vectors, dtype=np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


_embedders: Dict[Tuple[str, str], Embedder] = {}
_embedders_lock = threading.Lock()


def get_embedder(model_path: Optional[str] = None, tokenizer_path: Optional[str] = None) -> Embedder:
    """
    The shared Embedder for a model file. Defaults to the paths in
    [conversation_search], which recall uses too.
    """
    if model_path is None or tokenizer_path is None:
        from core.config import config
        model_path = model_path or config.conversation_search.model_path
        tokenizer_path = tokenizer_path or config.conversation_search.tokenizer_path
    key = (os.path.abspath(model_path), os.path.abspath(tokenizer_path))
    with _embedders_lock:
        embedder = _embedders.get(key)
        if embedder is None:
            embedder = Embedder(model_path, tokenizer_path)
            _embedders[key] = embedder
        return embedder
