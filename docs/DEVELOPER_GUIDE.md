# Developer and architecture guide

This guide explains how the repository is organized and how to make a small, verifiable change. It is written for contributors who are still learning Python, Git and JAX.

## 1. Two related workloads

The repository contains two separate educational workloads:

1. A synthetic dense-inference benchmark comparing NumPy, eager JAX and compiled JAX.
2. A small digits classifier used for bounded FGSM and PGD robustness probes.

They share the JAX package and engineering controls, but their results answer different questions. The synthetic matrix benchmark is not a measurement of the classifier, and the classifier experiment is not a production inference service.

## 2. Execution map

| Path | Responsibility |
|---|---|
| `benchmark.py` | Source-tree compatibility entry point |
| `jax_model_inference_benchmark/benchmark.py` | CLI parsing, benchmark orchestration and JSON/CSV output |
| `jax_model_inference_benchmark/inference.py` | Dense inference operation shared by benchmark backends |
| `jax_model_inference_benchmark/model.py` | Classifier definition, loss and training-related model operations |
| `jax_model_inference_benchmark/attacks.py` | Bounded FGSM and PGD perturbation functions |
| `jax_model_inference_benchmark/artifact.py` | Defensive model-artifact serialization and validation |
| `jax_model_inference_benchmark/serve.py` | Loopback-only educational HTTP demo |
| `scripts/train_baseline.py` | Train the small classifier and record baseline metrics |
| `scripts/eval_robustness.py` | Run the configured robustness evaluation |
| `scripts/compare_metrics.py` | Check recorded metrics against a reference and configuration |
| `scripts/repro.sh` | Run the documented local reproduction workflow |
| `tests/` | Regression and behavior tests |
| `.github/workflows/` | Automated checks, packaging and release workflows |
| `docs/` | Methodology, threat model, reproducibility and user guides |

## 3. How the benchmark runs

1. The CLI parses dimensions and repeat count.
2. NumPy creates deterministic float32 input arrays using seed 42.
3. JAX discovers its available devices and places inputs.
4. JAX compiles the inference function.
5. NumPy, eager JAX and compiled JAX are checked against a float64 reference.
6. Each timed invocation is synchronized before its elapsed time is recorded.
7. The command reports raw samples and summary statistics as JSON; an optional output directory also receives JSON and CSV files.

JAX operations can be asynchronous. Timing a dispatch without waiting for the result can measure launch overhead rather than completed computation. The synchronization step is therefore part of the measurement design.

## 4. How the robustness experiment runs

The training script creates a small classifier from the bundled scikit-learn digits data. The evaluation script applies the documented untargeted L-infinity FGSM and PGD probes to held-out examples. The perturbations are constrained to the stated epsilon budget and valid normalized pixel range.

Read [the threat model](THREAT_MODEL.md) and [the robustness report](ROBUSTNESS.md) before interpreting a result. These experiments are educational probes against one small model, not a general assessment of machine-learning security.

## 5. Safe development setup

The tested development environment is Python 3.12 on Linux x86_64. Use a virtual environment; do not install project dependencies into system Python.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python -m pip check
python -m pytest -q
```

For the complete training and robustness reproduction, follow [Reproducibility](REPRODUCIBILITY.md) and run:

```sh
bash scripts/repro.sh
```

The repository's lock files are platform- and interpreter-specific. Do not remove hashes or silently regenerate pins to make an installation pass. Investigate the incompatibility and document a separately verified environment instead.

## 6. A beginner-friendly change workflow

1. Read the relevant module and its tests before editing.
2. Identify one behavior to change; avoid combining unrelated refactors.
3. Add or update a test that would fail before the fix.
4. Make the smallest implementation change that satisfies the test.
5. Run the focused test, then the full test suite and relevant lint/type checks.
6. Inspect `git diff` for accidental files, generated outputs, secrets and unrelated formatting.
7. Open a pull request with the reason, test commands, observed results and limitations.

Useful Git commands:

```sh
git status --short
git switch -c fix/short-description
git diff --check
git diff
git add path/to/changed-file
git commit -m "Describe the change"
git push -u origin fix/short-description
```

Never commit virtual environments, API keys, private datasets, raw personal information or unreviewed generated artifacts.

## 7. Engineering boundaries

- Keep the CLI and installed package entry point compatible unless a deliberate breaking change is documented.
- Preserve the JSON and CSV report schema or version the schema before changing it.
- Do not label a run as GPU-backed unless the report identifies the actual GPU device.
- Treat shared-runner timings as smoke/repeatability evidence, not controlled hardware rankings.
- Keep benchmark correctness checks outside timed regions.
- Do not claim a security guarantee from a passing unit test or scanner result.
- Disclose AI assistance and retain attribution and license notices.

## 8. Where to go next

- [CLI usage](cli/README.md)
- [Experimental methodology](METHODOLOGY.md)
- [Research protocol](RESEARCH_PROTOCOL.md)
- [Reproducibility](REPRODUCIBILITY.md)
- [Threat model](THREAT_MODEL.md)
- [Contribution workflow](../CONTRIBUTING.md)
