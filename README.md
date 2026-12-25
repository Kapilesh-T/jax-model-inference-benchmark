# JAX Model Inference Benchmark

**Can small pixel changes fool a trained image classifier?** This project investigates that question with a JAX-trained neural network and bounded white-box adversarial attacks.

The repository has two distinct tracks: a CPU inference benchmark for comparing NumPy/eager-JAX/JIT execution, and an offline ML-security experiment. The results below are from the **trained classifier**, not the synthetic HTTP serving demo.

### Results at a glance

| Condition (mean held-out accuracy across five seeds) | Accuracy |
|---|---:|
| Clean images | 93.89% |
| PGD, epsilon = 0.10 | 60.00% |
| PGD, epsilon = 0.20 | 5.22% |

These headline values summarize the five-start PGD results detailed below; they are not results from the CPU inference benchmark.

## Adversarial robustness experiment

- **Dataset:** scikit-learn digits — 1,797 grayscale 8×8 images, normalized to [0, 1].
- **Model:** trained JAX MLP, 64 → 32 → 10, tanh hidden layer, cross-entropy; 160 full-batch gradient-descent steps.
- **Evaluation:** stratified 80/20 train/test split, five seeds (42–46), held-out test accuracy.
- **Threat model:** untargeted white-box L-infinity perturbations, clipped to [0, 1].
- **Attacks:** FGSM (one gradient-sign step), PGD (10 projected steps); PGD-5 uses five deterministic random starts and selects the highest-loss candidate per example from the clean input, all starts and every PGD iterate.
- **Runtime:** CPU; Python 3.12.16, JAX/JAXlib 0.12.1, NumPy 2.5.5, scikit-learn 1.10.0.

### Measured held-out accuracy

Mean ± population standard deviation across five seeds. Values are percentages; pp means percentage points.

| L∞ epsilon | FGSM | PGD-1 | PGD-5 |
|---:|---:|---:|---:|
| 0.00 | 93.89 ± 1.44 | 93.89 ± 1.44 | 93.89 ± 1.44 |
| 0.05 | 81.94 ± 2.30 | 81.72 ± 2.40 | 81.50 ± 2.43 |
| 0.10 | 61.06 ± 3.21 | 60.00 ± 3.47 | 59.61 ± 3.46 |
| 0.15 | 32.67 ± 3.70 | 27.67 ± 4.14 | 25.94 ± 3.95 |
| 0.20 | 9.22 ± 2.30 | 5.22 ± 1.72 | 3.94 ± 1.55 |
| 0.30 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![Five-seed held-out accuracy under FGSM and PGD attacks](docs/results/robustness.svg)

At epsilon 0.15, five-start PGD lowered mean accuracy by **1.72 percentage points** relative to one-start PGD; at epsilon 0.20, the difference was **1.28 pp**. These are modest descriptive results for this small model and configuration—not a general claim about other models.

**Reproduce the five-start experiment** (Linux x86_64, Python 3.12; installs dependencies from the committed hash-locked file):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m scripts.eval_robustness --restarts 5 \
  --output results/research/robustness-5-restarts.json
```

### Independent-stream follow-up (20 paired repetitions)

The larger follow-up uses separate deterministic seed streams for data splitting, model initialization and attack randomness. Each PGD-1/PGD-5 comparison shares the same model, test split and first attack key.

| Epsilon | PGD-1 mean accuracy | PGD-5 mean accuracy | Mean paired difference | Positive repetitions |
|---:|---:|---:|---:|---:|
| 0.10 | 60.60% | 60.08% | 0.51 pp | 17/20 |
| 0.15 | 28.14% | 26.19% | 1.94 pp | 20/20 |
| 0.20 | 5.15% | 3.49% | 1.67 pp | 20/20 |

These are descriptive results. All repetitions reuse the same finite digits dataset with overlapping splits; they are not 20 independently sampled datasets. The full protocol, limitations and report checksums are in [INDEPENDENT_STREAMS_FOLLOWUP.md](docs/INDEPENDENT_STREAMS_FOLLOWUP.md). The report is retained in [CI run 51815142005](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51815142005); external independent reproduction remains pending.

The evaluator trains each seed's model and evaluates the held-out split; a separate manual training step is not required. The exact five-seed report is [robustness-5-restarts.json](docs/results/robustness-5-restarts.json). The full experiment description, paired per-seed differences, threat model, provenance and limitations are in [docs/ROBUSTNESS.md](docs/ROBUSTNESS.md). The larger predeclared follow-up with independent split, initialization and attack random streams is specified in [docs/INDEPENDENT_STREAMS_FOLLOWUP.md](docs/INDEPENDENT_STREAMS_FOLLOWUP.md); its 20-replicate run completed in [CI run 51815142005](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51815142005). The run artifact retains the per-replicate seed and metric report; external independent reproduction remains pending. The one-start reference is preserved in [robustness.json](docs/results/robustness.json).

### What this demonstrates — and what it does not

**Demonstrates:** a reproducible, five-seed adversarial-robustness experiment on a trained toy classifier; numerical correctness checks; synchronized CPU timing; defensive input validation; and explicit separation of experimental evidence from the serving demo.

**Does not demonstrate:** universal JIT speedups, GPU performance, production security, certified robustness, a novel attack or defense, or independent research.

This is a small educational experiment on one 8×8 digits dataset and one MLP. The original five-seed analysis is descriptive; the 20-repetition follow-up still reuses one finite dataset and does not establish population-level generalization. PGD-5 is a limited empirical probe, not a worst-case guarantee or a substitute for stronger evaluations such as AutoAttack. Independent reproduction and review remain important.

## CPU inference benchmark

The separate benchmark compares NumPy, eager JAX and compiled JAX on deterministic synthetic float32 workloads, checks results against a float64 reference, synchronizes JAX execution and reports latency distributions.

```bash
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 200 --output results
python -m pytest -q
```

See [methodology](docs/METHODOLOGY.md), [CLI guide](docs/cli/README.md), [developer guide](docs/DEVELOPER_GUIDE.md), [research protocol](docs/RESEARCH_PROTOCOL.md), and [reproducibility instructions](docs/REPRODUCIBILITY.md).

For a clean Linux x86_64 / Python 3.12 development run, `bash scripts/repro.sh` creates a virtual environment, installs the hash-locked dependencies, runs checks and tests, and generates CPU benchmark and baseline robustness artifacts. The separate command above reproduces the five-start PGD report.

## Project architecture

![JAX inference benchmark architecture](assets/visuals/jax-benchmark.png)

*Explanatory workflow diagram for the inference benchmark, not an execution screenshot.*

## Local serving demo

Run `python serve.py` and POST a JSON array of eight numbers to `http://127.0.0.1:8000/predict`. This HTTP demo uses fixed synthetic weights; it is **not** the trained digits classifier and is not a trained-model deployment. It validates inputs, accepts only local Host headers, limits concurrent workers and binds only to loopback. See [security scope](SECURITY.md).

## GPU experiment

[External NVIDIA benchmark data and an analytical L4 estimate](docs/EXTERNAL_GPU_EVIDENCE.md) are research context only, not measurements from this repository. No GPU speedup is claimed. Follow the [official JAX installation guidance](https://docs.jax.dev/en/latest/installation.html) for a compatible NVIDIA environment; do not reuse CPU dependency pins blindly.

## Status

CPU smoke tests and experiment artifacts are tracked in GitHub Actions. The documented CPU timing exercise is exploratory, not a controlled hardware comparison. Full benchmark and robustness reproduction by an independent learner, and repository-specific NVIDIA GPU measurements, remain pending. No GPU speedup is claimed.

## Releases and project links

- [Latest validated release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/latest)
- [Changelog and historical release provenance](CHANGELOG.md) — detailed rc2–rc5 notes, commit references, CI evidence and checksums are kept here.
- [Release provenance for v0.2.0](docs/RELEASE_0.2.0.md)
- [CPU test workflow](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml) · [All GitHub Actions](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions)
- [Project site](https://kapilesh-t.github.io/jax-model-inference-benchmark/) · [Project wiki](https://github.com/Kapilesh-T/jax-model-inference-benchmark/wiki)
- [Author portfolio — Kapilesh T](https://kapilesh-t.github.io/Kapilesh-T/) · [ORCID — 0009-0007-7786-8739](https://orcid.org/0009-0007-7786-8739)

**Software citation:** Kapilesh T. (2026). *JAX Model Inference Benchmark* [Educational software]. [GitHub repository](https://github.com/Kapilesh-T/jax-model-inference-benchmark).

## Disclosure

Initial implementation and enhancements are AI-assisted. The repository is educational software; benchmark measurements, adversarial results and security claims are limited to the stated configurations and evidence.
