"""Optional CPU menu ranking. The result contains positions, never commands."""

from __future__ import annotations

import re
from hashlib import sha256
from pathlib import Path
from typing import Sequence

from .proposal_validator import MenuLookup, parse_proposal

# The only pack this code accepts: file name -> (size in bytes, SHA-256).
PACK_FILES = {
    "tokenizer.json": (466247,
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "model.onnx": (23046789,
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
}


def _verified(path: Path, size: int, digest: str) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or sha256(data).hexdigest() != digest:
        raise ValueError("Unrecognised local model file")
    return data


def read_pack(directory: Path) -> dict[str, bytes]:
    """Read the pinned files into memory and check them. Parses nothing."""
    return {name: _verified(directory / name, *pin) for name, pin in PACK_FILES.items()}


def checked_names(names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)) or not 1 <= len(names) <= 256:
        raise ValueError("Expected a menu of 1 to 256 dishes")
    names = tuple(names)
    if any(type(n) is not str or not 1 <= len(n.strip()) <= 120 for n in names):
        raise ValueError("Invalid dish name")
    return names


class LocalMenu:
    """Build once per published menu revision. Discard on restaurant changes."""

    def __init__(self, directory: Path, names: Sequence[str]):
        names = checked_names(names)
        self._load(read_pack(directory), names)

    @classmethod
    def _from_verified(cls, contents: dict[str, bytes], names: tuple[str, ...]) -> LocalMenu:
        """Only for the results of read_pack and checked_names."""
        menu = cls.__new__(cls)
        menu._load(contents, names)
        return menu

    def _load(self, contents: dict[str, bytes], names: tuple[str, ...]) -> None:
        # The bytes are verified before any native parser sees them. Pass exactly
        # those, without reopening a path or loading external tensor files.
        self._names = names
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        tok = Tokenizer.from_str(contents["tokenizer.json"].decode("utf-8"))
        tok.padding = None
        self._tokenizer = tok.compile()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            contents["model.onnx"], options, providers=["CPUExecutionProvider"])
        self._inputs = {field.name for field in self._session.get_inputs()}
        self._menu = np.stack([self._encode(name) for name in self._names])

    def _encode(self, text: str):
        np = self._np
        ids = np.array([self._tokenizer.encode(text.lower()).ids], dtype=np.int64)
        fields = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                  "token_type_ids": np.zeros_like(ids)}
        hidden = self._session.run(None, {k: fields[k] for k in self._inputs})[0]
        vector = hidden[0].mean(axis=0)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid model output")
        return vector / norm

    def suggest(self, raw: str | bytes) -> tuple[int, ...]:
        proposal = parse_proposal(raw)
        if not isinstance(proposal, MenuLookup):
            raise ValueError("Only menu lookups are accepted")
        # A dish name cannot establish ingredient or dietary safety.
        # Decline common restrictions even if the model ranks a close match.
        if re.search(r"\b(?:no|not|never|without|except|avoid|exclude|excluding|"
                     r"allerg\w*|intoleran\w*|free|vegan|vegetarian|halal|kosher|"
                     r"safe|contains?|don['?]?t|can['?]?t|cannot)\b", proposal.query, re.I):
            return ()
        # Do not substitute a different dish on embedding similarity alone.
        # Keep concrete words from the request, ignoring only connecting words.
        words = set(re.findall(r"\w+", proposal.query.casefold()))
        words -= {"a", "an", "the", "with", "from", "and", "of", "some", "please"}
        if not words:
            return ()
        scores = self._menu @ self._encode(proposal.query)
        ranked = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
        # Experimental similarity floor. This is not a confidence score.
        return tuple(
            i for i in ranked if scores[i] >= 0.50
            and words.issubset(re.findall(r"\w+", self._names[i].casefold()))
        )[:3]
