"""Verify a trusted SHA-256 digest before loading an array-only model artifact."""
import hashlib
import hmac
import io
import re
import zipfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .model import Weights

SHAPES = ((64, 32), (32,), (32, 10), (10,))
NAMES = Weights._fields
MAX_BYTES = 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 1024 * 1024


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

    # NPZ is a ZIP archive. A small compressed file can expand to a very
    # large allocation when NumPy reads a member, so inspect central-directory
    # sizes and member names before handing the verified bytes to NumPy.
    expected_members = {f"{name}.npy" for name in NAMES}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if len(members) != len(expected_members) or {
                    member.filename for member in members} != expected_members:
                raise ValueError("unexpected model artifact archive members")
            total_uncompressed = sum(member.file_size for member in members)
            if (total_uncompressed > MAX_UNCOMPRESSED_BYTES
                    or any(member.is_dir() or member.file_size > MAX_UNCOMPRESSED_BYTES
                           for member in members)):
                raise ValueError("model artifact uncompressed size limit exceeded")
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid model artifact archive") from exc

    # Use the exact verified bytes; disallow object arrays and pickle.
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        values = [arrays[name] for name in NAMES]
        for value, shape in zip(values, SHAPES, strict=True):
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError("invalid model weight array")
        return Weights(*(jnp.asarray(value) for value in values))
