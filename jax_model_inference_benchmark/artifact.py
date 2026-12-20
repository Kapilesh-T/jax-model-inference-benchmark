"""Verify a trusted SHA-256 digest before loading an array-only model artifact."""
import hashlib
import hmac
import re
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .model import Weights

SHAPES = ((64, 32), (32,), (32, 10), (10,))
NAMES = Weights._fields
MAX_BYTES = 1024 * 1024


def save_weights(path: Path, weights: Weights) -> str:
    if path.suffix != ".npz":
        raise ValueError("expected an .npz path")
    np.savez(path, w1=np.asarray(weights.w1), b1=np.asarray(weights.b1),
             w2=np.asarray(weights.w2), b2=np.asarray(weights.b2), allow_pickle=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    return digest


def load_weights(path: Path, expected_digest: str) -> Weights:
    """The caller must obtain expected_digest from a trusted channel."""
    if not re.fullmatch("[0-9a-f]{64}", expected_digest):
        raise ValueError("invalid expected digest")
    with path.open("rb") as handle:
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or not hmac.compare_digest(
            hashlib.sha256(raw).hexdigest(), expected_digest):
        raise ValueError("model artifact integrity check failed")
    # Use the exact verified bytes; disallow object arrays and pickle.
    import io
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        if set(arrays.files) != set(NAMES):
            raise ValueError("unexpected weight names")
        values = [arrays[name] for name in NAMES]
        for value, shape in zip(values, SHAPES, strict=True):
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError("invalid model weight array")
        return Weights(*(jnp.asarray(value) for value in values))
