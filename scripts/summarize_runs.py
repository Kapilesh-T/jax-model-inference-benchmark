"""Summarize fresh-process CPU results without selecting a fastest run."""
import json
import statistics
import sys
from pathlib import Path


def summarize(root):
    runs = [json.loads((root / f"run-{i}" / "benchmark.json").read_text())
            for i in range(1, 6)]
    keys = ("shape", "dtype", "seed", "repeats", "jax", "numpy", "devices", "environment")
    for run in runs[1:]:
        if any(run[key] != runs[0][key] for key in keys):
            raise ValueError("Inconsistent benchmark metadata")
    results = {}
    for backend in ("numpy", "jax_eager", "jax_jit"):
        medians = [next(row["median_ms"] for row in run["results"]
                        if row["backend"] == backend) for run in runs]
        results[backend] = {"run_medians_ms": medians,
                            "median_of_medians_ms": statistics.median(medians),
                            "min_ms": min(medians), "max_ms": max(medians)}
    return {"runs": 5, "samples_per_backend_per_run": runs[0]["repeats"],
            "metadata": {key: runs[0][key] for key in keys},
            "results": results,
            "limits": "Shared CI host; inspect recorded CPU affinity and thread environment. "
                      "Internal thread counts and host clocks are not fully controlled."}


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    output = summarize(directory)
    (directory / "run-summary.json").write_text(json.dumps(output, indent=2) + "\n")
