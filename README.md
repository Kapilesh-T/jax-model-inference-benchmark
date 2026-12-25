# JAX Model Inference Benchmark

<div align="center">

### Understand JAX execution. Measure inference carefully. Explore adversarial robustness.

**An educational engineering and ML-security project** combining a reproducible CPU inference benchmark with a small JAX classifier robustness study.

[![CPU tests](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml)
[![Documentation PDF](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/learning-guide-pdf.yml/badge.svg)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/learning-guide-pdf.yml)
[![Latest release](https://img.shields.io/github/v/release/Kapilesh-T/jax-model-inference-benchmark)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases)

[Quick start](#quick-start) · [Visual architecture](#visual-architecture) · [Learning path](#learn-the-project) · [Research scope](#research-scope) · [Documentation](#documentation)

</div>

---

## Project at a glance

| Track | What is implemented | What it teaches |
|---|---|---|
| **JAX inference benchmark** | NumPy, eager JAX and JIT JAX comparison | Shapes, dtypes, compilation, synchronization and latency statistics |
| **ML security experiment** | Small digits classifier with bounded FGSM/PGD evaluation | Threat models, gradients, perturbation budgets and empirical robustness |
| **Developer toolkit** | CLI, validation, tests, packaging and reproducibility scripts | Defensive Python engineering and repeatable workflows |
| **Research workflow** | Protocols, per-seed reports and experiment documentation | Evidence quality, limitations and cautious interpretation |

<blockquote>
<strong>Scope:</strong> This is educational CPU-focused software. It does not claim universal JIT speedups, measured GPU performance, production security, certified robustness or peer-reviewed research novelty.
</blockquote>

## Visual architecture

![JAX benchmark and inference execution path](assets/visuals/jax-benchmark.png)

**Benchmark lifecycle**

![Detailed benchmark lifecycle](assets/visuals/benchmark-lifecycle.svg)

**JAX execution lifecycle**

![JAX tracing and compilation lifecycle](assets/visuals/jax-execution-lifecycle.svg)

These diagrams explain the intended workflow; they are not captured execution screenshots or benchmark results.

## Quick start

The repository's full development suite is pinned and tested for **Python 3.12 on Linux x86_64**. Other environments are not validated by that statement.

```bash
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 200 --output results
python -m pytest -q
```

For a complete reproduction, use [the reproducibility guide](docs/REPRODUCIBILITY.md) and `bash scripts/repro.sh`. Keep the environment isolated and do not remove dependency hashes.

## Learn the project

The documentation is organized as a progression rather than a list of disconnected files:

1. **Start here:** [Visual learning notebook](docs/LEARNING_GUIDE.md) — arrays, shapes, JIT, synchronization and exercises.
2. **Navigate the code:** [Developer and architecture guide](docs/DEVELOPER_GUIDE.md).
3. **Run the interface:** [CLI guide](docs/cli/README.md).
4. **Understand timing:** [Benchmark methodology](docs/METHODOLOGY.md).
5. **Understand adversarial evaluation:** [Threat model](docs/THREAT_MODEL.md) and [robustness report](docs/ROBUSTNESS.md).
6. **Plan experiments:** [Research protocol](docs/RESEARCH_PROTOCOL.md).

**PDF notebook:** [Download the JAX Model Inference Benchmark Learning Guide (PDF)](docs/JAX_Model_Inference_Benchmark_Learning_Guide.pdf) directly from this repository. The PDF is generated from the version-controlled [learning guide](docs/LEARNING_GUIDE.md). The [PDF build workflow](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/learning-guide-pdf.yml) validates the generated document.

## Research scope

The inference benchmark compares the same synthetic dense workload across NumPy, eager JAX and compiled JAX. Correctness checks precede timing; JAX results are synchronized so the measurement includes completed work. Reports retain raw samples and summary statistics.

The separate ML-security experiment evaluates a small classifier on the scikit-learn 8×8 digits dataset using bounded, untargeted FGSM and PGD probes. See [experiment scope and results](docs/ROBUSTNESS.md), [threat model](docs/THREAT_MODEL.md), and [research protocol](docs/RESEARCH_PROTOCOL.md).

![Five-seed digits classifier robustness results](docs/results/robustness.svg)

*Existing measured toy-experiment result; consult the report for exact configuration, provenance and limitations. It is not a certified robustness result.*

## Source, releases and project context

- [Latest source ZIP](https://github.com/Kapilesh-T/jax-model-inference-benchmark/archive/refs/heads/main.zip)
- [Latest validated release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/latest)
- [CI evidence](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions)
- [Project site](https://kapilesh-t.github.io/jax-model-inference-benchmark/)
- [Project wiki](https://github.com/Kapilesh-T/jax-model-inference-benchmark/wiki)
- [Author portfolio — Kapilesh T](https://kapilesh-t.github.io/Kapilesh-T/)
- [ORCID — 0009-0007-7786-8739](https://orcid.org/0009-0007-7786-8739)

**Software citation:** Kapilesh T. (2026, December 20). *JAX Model Inference Benchmark (v0.3.0)* [Educational software]. [GitHub release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.3.0). This is an educational software citation; implementation and enhancements are AI-assisted, and independent reproduction remains a learning milestone.

## Important boundaries

- Shared CI timings are exploratory, not controlled hardware rankings.
- No GPU speedup is claimed from CPU runs or third-party GPU estimates.
- The HTTP demo uses synthetic weights and is not a trained-model deployment.
- Empirical FGSM/PGD accuracy is not a formal robustness certificate.
- AI-assisted implementation is disclosed; learners should reproduce experiments and explain the code independently.

