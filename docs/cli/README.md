# Command-line interface

[Repository home](../../README.md) · [Architecture](../ARCHITECTURE.md)

The project exposes one benchmark command:

- Installed package: `jax-benchmark`
- Source checkout: `python benchmark.py`

Both entry points call the same implementation in `jax_model_inference_benchmark.benchmark`. The top-level script is a compatibility wrapper; it does not contain a second benchmark implementation.

## Install

Use the repository's tested Python 3.12 environment and hash-locked dependencies:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python -m pip check
```

For the installed command, build and install the wheel using the procedure in [Reproducibility](../REPRODUCIBILITY.md). The package entry point is declared in `pyproject.toml` as `jax-benchmark`.

## Usage

```sh
jax-benchmark --help
jax-benchmark
jax-benchmark --batch 128 --width 256 --outputs 128 --repeats 200
jax-benchmark --batch 128 --width 256 --outputs 128 --repeats 200 --output results
```

From a source checkout, replace `jax-benchmark` with `python benchmark.py`.

## Arguments

| Argument | Default | Accepted range | Meaning |
|---|---:|---:|---|
| `--batch` | 128 | 1–2048 | Number of input rows |
| `--width` | 256 | 1–2048 | Input feature and hidden matrix width |
| `--outputs` | 128 | 1–2048 | Output feature count |
| `--repeats` | 200 | 1–1000 | Timed calls per backend |
| `--output` | Not set | Filesystem path | Optional directory for JSON and CSV reports |

The matrix operation is `X @ W + b`, with shapes `(batch, width) @ (width, outputs) + (outputs,)`. Inputs are deterministic float32 arrays generated with seed 42. All three dimensions are independently bounded; their product is not a separate memory-budget guarantee. Large valid shapes can still require substantial memory.

Invalid dimensions and repeat counts are rejected by argparse with a concise error and exit status 2. The benchmark does not expose a device-selection flag. JAX selects the available backend according to its installation and environment; inspect the `devices` field in the JSON report. The committed CI configuration explicitly sets `JAX_PLATFORMS=cpu`.

## Robustness evaluator

The separate offline classifier experiment has its own command:

```sh
python -m scripts.eval_robustness --output results/robustness.json
python -m scripts.eval_robustness --restarts 5 --output results/robustness-5-restarts.json
python -m scripts.eval_robustness --smoke --restarts 2
```

`--restarts` accepts 1–20 PGD random starts per epsilon and defaults to 1, preserving the checked-in reference experiment. With multiple starts, the evaluator selects the highest cross-entropy candidate independently for each test example. This experiment is separate from the dense inference benchmark and may take longer as the restart count increases.

## Output

The command always prints a JSON report to standard output. If `--output DIR` is supplied, it also creates:

- `DIR/benchmark.json` — complete metadata and raw per-call latency samples.
- `DIR/benchmark.csv` — one summary row per backend (`numpy`, `jax_eager`, `jax_jit`).

The JSON report includes:

- Python, platform, processor, JAX and NumPy versions.
- Detected JAX devices and environment/thread configuration.
- Workload shape, dtype, deterministic seed and repeat count.
- Backend initialization, input placement and JIT compilation intervals.
- Median, p95 and IQR latency, raw samples and rows/second for each backend.

The benchmark synchronizes JAX results before stopping each timer. It performs a float64 reference correctness comparison outside timed regions. JIT compilation and initial backend setup are reported separately from steady-state measurements.

## Interpreting results

- Compare the same workload, software stack and hardware. Do not compare CPU and GPU results as if they were the same experiment.
- JAX eager and JIT timings measure different execution paths. Compilation overhead is reported separately; do not silently add or remove it when presenting a result.
- The NumPy backend is a reference implementation, not a guarantee of identical threading or hardware execution.
- Median, p95 and IQR describe samples within one process. They do not quantify between-process uncertainty.
- Repeat runs in fresh processes and retain the raw reports. Follow [Experimental methodology](../METHODOLOGY.md) for matched CPU availability and workload sweeps.
- Shared GitHub-hosted runner timings are exploratory CI evidence, not controlled hardware rankings.
- This is an educational dense-inference benchmark. It does not establish production performance, universal JIT speedups or independent GPU results.

## Troubleshooting

**`jax-benchmark: command not found`**

The wheel may not be installed in the active environment. Activate the virtual environment and install the built wheel, or run `python benchmark.py` from the repository root.

**JAX reports an unexpected device**

Inspect the `devices` and `environment.thread_environment` fields. Check the JAX installation and relevant platform configuration. Do not describe a run as GPU-backed unless the report identifies the GPU device.

**An argument is rejected**

Use `--help` and keep dimensions within 1–2048 and repeats within 1–1000. A valid range does not guarantee that a workload fits available memory.

**The output directory cannot be written**

Choose a directory for which the current user has write permission. The command creates the directory if it does not exist.

---

## Maintainer links

[GitHub](https://github.com/Kapilesh-T) · [Portfolio](https://kapilesh-t.github.io/Kapilesh-T/) · [LinkedIn](https://www.linkedin.com/in/kapilesh-t/) · [Google Developer](https://g.dev/kapilesht) · [NVIDIA Developer Forums](https://forums.developer.nvidia.com/u/kapilesh) · [GitLab](https://gitlab.com/tkapilesh2008) · [DEV Community](https://dev.to/kapilesh) · [ORCID](https://orcid.org/0009-0007-7786-8739)
