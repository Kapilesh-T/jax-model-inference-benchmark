"""Reproducible synthetic dense inference benchmark."""
import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path
from collections.abc import Callable
from typing import Any, TypedDict, TypeVar
from numpy.typing import NDArray

import jax
import numpy as np

from .inference import inference


ValueT = TypeVar("ValueT")
FloatArray = NDArray[np.float32]


class Measurements(TypedDict):
    median_ms: float
    p95_ms: float
    iqr_ms: float
    samples_ms: list[float]


class ResultRow(Measurements):
    backend: str
    rows_per_second: float


def synchronize(value: ValueT) -> ValueT:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    return value


def measure(fn: Callable[..., object], args: tuple[object, ...], repeats: int) -> Measurements:
    synchronize(fn(*args))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        synchronize(fn(*args))
        samples.append((time.perf_counter() - start) * 1000)
    return {"median_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95)),
            "iqr_ms": float(np.percentile(samples, 75) - np.percentile(samples, 25)),
            "samples_ms": samples}


def prepare_device_args(args: tuple[FloatArray, ...]) -> tuple[tuple[jax.Array, ...], list[str], float, float]:
    """Initialize the backend before timing workload placement."""
    start = time.perf_counter()
    devices = [str(device) for device in jax.devices()]
    synchronize(jax.device_put(np.zeros(1, dtype=np.float32)))
    init_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    device_args = tuple(synchronize(jax.device_put(a)) for a in args)
    transfer_ms = (time.perf_counter() - start) * 1000
    return device_args, devices, init_ms, transfer_ms


def environment_metadata() -> dict[str, object]:
    """Record CPU availability and thread-related environment, not thread counts."""
    affinity = (sorted(os.sched_getaffinity(0))
                if hasattr(os, "sched_getaffinity") else None)
    return {
        "logical_cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "available_logical_cpu_count": len(affinity) if affinity is not None else None,
        "thread_environment": {
            key: os.environ.get(key) for key in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                "XLA_FLAGS", "JAX_PLATFORMS",
            )
        },
        "jax_matmul_precision": "highest",
    }


def benchmark(batch: int = 128, width: int = 256, outputs: int = 128, repeats: int = 200) -> dict[str, Any]:
    if not all(1 <= v <= 2048 for v in (batch, width, outputs)):
        raise ValueError("Dimensions must be between 1 and 2048")
    if not 1 <= repeats <= 1000:
        raise ValueError("Repeats must be between 1 and 1000")
    rng = np.random.default_rng(42)
    args = tuple(rng.standard_normal(s).astype(np.float32)
                 for s in [(batch, width), (width, outputs), (outputs,)])
    device_args, devices, init_ms, transfer = prepare_device_args(args)
    start = time.perf_counter()
    with jax.default_matmul_precision("highest"):
        compiled = jax.jit(inference).lower(*device_args).compile()
    compile_ms = (time.perf_counter() - start) * 1000
    # Independent float64 reference, outside all timed regions.
    x64, w64, b64 = (a.astype(np.float64) for a in args)
    expected = x64 @ w64 + b64
    rows: list[ResultRow] = []
    backends: list[tuple[str, Callable[..., Any], tuple[Any, ...]]] = [
        ("numpy", inference, args),
        ("jax_eager", inference, device_args),
        ("jax_jit", compiled, device_args),
    ]
    for name, fn, inputs in backends:
        with jax.default_matmul_precision("highest"):
            np.testing.assert_allclose(np.asarray(fn(*inputs)), expected,
                                       rtol=1e-3, atol=1e-3)
            metrics = measure(fn, inputs, repeats)
        rows.append({"backend": name, **metrics,
                     "rows_per_second": batch * 1000 / metrics["median_ms"]})
    return {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "jax": jax.__version__,
            "numpy": np.__version__, "devices": devices,
            "environment": environment_metadata(),
            "shape": [batch, width, outputs], "dtype": "float32", "seed": 42,
            "repeats": repeats, "backend_init_ms": init_ms,
            "transfer_ms": transfer, "compile_ms": compile_ms, "results": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [("batch", 128), ("width", 256), ("outputs", 128),
                          ("repeats", 200)]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = benchmark(args.batch, args.width, args.outputs, args.repeats)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "benchmark.json").write_text(json.dumps(result, indent=2))
        with (args.output / "benchmark.csv").open("w", newline="") as handle:
            fields = ["backend", "median_ms", "p95_ms", "iqr_ms", "rows_per_second"]
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(result["results"])


if __name__ == "__main__":
    main()
