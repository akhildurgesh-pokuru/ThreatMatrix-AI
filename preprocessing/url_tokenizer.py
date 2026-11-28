"""Character-level tokenisation of canonical URLs (Pipeline B).

Index 0 is padding and index 1 is the unknown character. The vocabulary is built
from the training partition only. Sequences are padded and truncated at the end,
which keeps the host and the start of the path.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

PAD_ID = 0
UNK_ID = 1
TOKENIZER_VERSION = "char-1"


class CharTokenizer:
    def __init__(self, max_len: int = 200, min_count: int = 5, max_vocab: int = 200):
        self.max_len, self.min_count, self.max_vocab = max_len, min_count, max_vocab
        self.char_to_id: dict[str, int] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.char_to_id) + 2

    def fit(self, urls: Sequence[str]) -> "CharTokenizer":
        counts: Counter[str] = Counter()
        for url in urls:
            counts.update(url)
        kept = [c for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if n >= self.min_count]
        self.char_to_id = {c: i + 2 for i, c in enumerate(kept[: self.max_vocab])}
        return self

    def encode(self, urls: Sequence[str]) -> np.ndarray:
        if not self.char_to_id:
            raise RuntimeError("CharTokenizer is not fitted.")
        out = np.zeros((len(urls), self.max_len), dtype=np.int16)
        get = self.char_to_id.get
        for row, url in enumerate(urls):
            ids = [get(c, UNK_ID) for c in url[: self.max_len]]
            out[row, : len(ids)] = ids
        return out

    def truncation_rate(self, urls: Sequence[str]) -> float:
        return float(np.mean([len(u) > self.max_len for u in urls])) if len(urls) else 0.0

    def to_dict(self) -> dict:
        return {"version": TOKENIZER_VERSION, "max_len": self.max_len, "min_count": self.min_count,
                "max_vocab": self.max_vocab, "padding": "post", "truncating": "post",
                "pad_id": PAD_ID, "unk_id": UNK_ID, "char_to_id": self.char_to_id}

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != TOKENIZER_VERSION:
            raise ValueError(f"Unsupported tokenizer version: {data.get('version')}")
        tok = cls(data["max_len"], data["min_count"], data["max_vocab"])
        tok.char_to_id = data["char_to_id"]
        return tok
