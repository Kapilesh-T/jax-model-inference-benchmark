![JAX Model Inference Benchmark — CPU inference and ML robustness lab](assets/visuals/jax-lab-hero.svg)

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-CPU%20Lab-76B900?style=for-the-badge&logo=google)](https://github.com/google/jax)
[![CPU CI](https://img.shields.io/github/actions/workflow/status/Kapilesh-T/jax-model-inference-benchmark/ci.yml?branch=main&style=for-the-badge&label=CPU%20CI)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml)
[![Package](https://img.shields.io/github/actions/workflow/status/Kapilesh-T/jax-model-inference-benchmark/package.yml?branch=main&style=for-the-badge&label=Package)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/package.yml)
[![Visual Learning PDF](https://img.shields.io/badge/PDF-Visual%20Learning%20Guide-B31B1B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/learning-guide-pdf.yml)
[![License](https://img.shields.io/github/license/Kapilesh-T/jax-model-inference-benchmark?style=for-the-badge)](LICENSE)

**A learning lab for numerical performance, reproducibility and adversarial ML.**

[Architecture](docs/ARCHITECTURE.md) · [CLI guide](docs/cli/README.md) · [Robustness results](docs/ROBUSTNESS.md) · [Methodology](docs/METHODOLOGY.md) · [Security](SECURITY.md)

</div>

[JAX benchmark showcase](https://kapilesh-t.github.io/jax-model-inference-benchmark/)

---


## 🌐 Maintainer & professional links

<div align="center">

[![Portfolio](https://img.shields.io/badge/Portfolio-Visit%20website-76B900?style=for-the-badge&logo=googlechrome&logoColor=white)](https://kapilesh-t.github.io/Kapilesh-T/)
[![GitHub](https://img.shields.io/badge/GitHub-Projects-181717?style=for-the-badge&logo=github)](https://github.com/Kapilesh-T)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Professional%20profile-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/kapilesh-t/)
[![Google Developer](https://img.shields.io/badge/Google%20Developer-Profile-4285F4?style=for-the-badge&logo=google)](https://g.dev/kapilesht)
[![NVIDIA Developer](https://img.shields.io/badge/NVIDIA-Developer%20Forums-76B900?style=for-the-badge&logo=nvidia)](https://forums.developer.nvidia.com/u/kapilesh)
[![GitLab](https://img.shields.io/badge/GitLab-Profile-FC6D26?style=for-the-badge&logo=gitlab)](https://gitlab.com/tkapilesh2008)
[![DEV Community](https://img.shields.io/badge/DEV-Technical%20articles-0A0A0A?style=for-the-badge&logo=dev.to)](https://dev.to/kapilesh)
[![ORCID](https://img.shields.io/badge/ORCID-Researcher%20profile-A6CE39?style=for-the-badge&logo=orcid)](https://orcid.org/0009-0007-7786-8739)

</div>

**Project site:** [JAX benchmark showcase](https://kapilesh-t.github.io/jax-model-inference-benchmark/)

**Learning evidence:** [NVIDIA AI for All certificate details](https://www.linkedin.com/in/kapilesh-t/details/certifications/) · [Google Developer JAX/NVIDIA learning badge](https://me.developers.google.com/badges/playlists/scale-and-serve-jax-models-on-nvidia-gpus?u=kapilesht) · [NVIDIA community badge](https://me.developers.google.com/badges/nvidia-developer?u=kapilesht) · [Google Cybersecurity certificate verification](https://www.coursera.org/verify/FJLXEW1Q1BS0)

**Published technical notes:** [Linux file-organizer dry-run](https://dev.to/kapilesh/testing-bash-file-organizer-dry-run-mode-in-termux-462n) · [JAX CPU JIT timing exercise](https://dev.to/kapilesh/jax-jit-on-a-cpu-my-first-call-vs-second-call-timing-experiment-4mmf)


## 🔬 Project overview

This repository contains two related but distinct educational workstreams:

1. **CPU inference benchmark** — compare NumPy, eager JAX and compiled JAX on a synthetic dense workload.
2. **Offline ML robustness experiment** — evaluate bounded adversarial perturbations against a small handwritten-digit classifier.

The local HTTP demo is a third, separate demonstration using fixed synthetic weights. It is not a deployment of the trained digits classifier.

<table>
<tr>
<td align="center" width="33%"><h2>01</h2><sub>CPU benchmark</sub></td>
<td align="center" width="33%"><h2>02</h2><sub>Robustness experiment</sub></td>
<td align="center" width="33%"><h2>03</h2><sub>Local HTTP demo</sub></td>
</tr>
</table>

**What this demonstrates:** numerical correctness checks, synchronized CPU timings, defensive input validation and measured model behavior on a toy dataset.

**What this does not demonstrate:** universal JIT speedup, measured GPU performance, production security or independent research.

## 🧭 Architecture at a glance

![JAX project architecture showing the separate CPU benchmark, offline robustness experiment and local HTTP demonstration](assets/visuals/jax-workstreams.svg)

Existing detailed benchmark illustration: ![JAX benchmark and ML robustness architecture](assets/visuals/jax-benchmark.png)

See the detailed [architecture guide](docs/ARCHITECTURE.md) for component responsibilities, execution flows and verification boundaries.

```mermaid
flowchart TD
    A[CLI / benchmark] --> B[NumPy]
    A --> C[JAX eager]
    A --> D[JAX JIT]
    B --> E[Correctness reference]
    C --> E
    D --> E
    E --> F[Latency and throughput reports]
    G[Reproduction script] --> H[Train toy classifier]
    H --> I[FGSM / PGD evaluation]
    I --> J[Robustness metrics]
    K[Pytest + static checks] --> L[GitHub Actions]
```

## ⚡ Quick start

**Validated environment:** Python 3.12 on Linux x86_64 for the full development suite. Other Python versions and platforms are not validated by this repository's pinned dependency stack.

```bash
git clone https://github.com/Kapilesh-T/jax-model-inference-benchmark.git
cd jax-model-inference-benchmark

python -m venv .venv
source .venv/bin/activate

python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 200 --output results
python -m pytest -q
```

The benchmark records backend initialization, workload placement and compilation separately, then reports median, p95, interquartile range, throughput, raw samples and environment metadata. JAX results are synchronized before timing ends.

See the [CLI reference](docs/cli/README.md) for all supported options and [reproducibility guide](docs/REPRODUCIBILITY.md) for the locked build toolchain.

## 📊 Recorded robustness experiment

The small classifier uses 8×8 grayscale images from the scikit-learn digits dataset. The following are documented five-seed CPU results:

| Condition | Mean accuracy |
|---|---:|
| Clean images | **93.89%** |
| PGD, ε = 0.10 | 60.00% |
| PGD, ε = 0.20 | 5.22% |

![Five-seed digits classifier robustness results](docs/results/robustness.svg)

These measurements describe this toy model and experiment only. They are not certified robustness, a general assessment of ML security or a claim about real-world vision systems.

- [Experiment scope and results](docs/ROBUSTNESS.md)
- [Threat model](docs/THREAT_MODEL.md)
- [Research protocol](docs/RESEARCH_PROTOCOL.md)
- [Raw results and methodology](docs/METHODOLOGY.md)

## 🧰 Development and verification

```bash
python -m pytest -q
ruff check .
mypy jax_model_inference_benchmark
```

The GitHub Actions workflows run CPU tests, static checks, coverage, robustness reproduction, repeated CPU benchmarks, dependency audit, clean-container reproduction and package/container validation.

- [CPU CI history](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml)
- [Package workflow](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/package.yml)
- [All workflow runs](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions)

Workflow definitions and badges are not a substitute for checking the exact commit and run result.

## 🖥️ Local serving demo

Run `python serve.py` and POST a JSON array of eight numbers to `http://127.0.0.1:8000/predict`. The service uses fixed synthetic weights, validates inputs, accepts only local Host headers, limits concurrent workers and binds only to loopback.

This is a defensive local demo, not a production server. See [security scope](SECURITY.md).

## 🟢 NVIDIA GPU work

[External NVIDIA benchmark data and analytical L4 estimate](docs/EXTERNAL_GPU_EVIDENCE.md) are research context only; neither is a measured result for this repository.

A real GPU experiment remains pending. Run only in a compatible NVIDIA environment, use the [official JAX installation guidance](https://docs.jax.dev/en/latest/installation.html), set `JAX_PLATFORMS=cuda` to avoid silent CPU fallback, and record GPU, driver, package versions and raw results. Do not reuse CPU dependency pins blindly for CUDA.

## 📚 Documentation map

| Guide | Purpose |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | System components and execution flows |
| [CLI reference](docs/cli/README.md) | Command-line usage |
| [Developer guide](docs/DEVELOPER_GUIDE.md) | Development workflow |
| [Reproducibility](docs/REPRODUCIBILITY.md) | Locked environment and reproduction |
| [Benchmark methodology](docs/METHODOLOGY.md) | Measurement policy |
| [Robustness experiment](docs/ROBUSTNESS.md) | Model, attacks and results |
| [Threat model](docs/THREAT_MODEL.md) | Security assumptions and exclusions |
| [Research protocol](docs/RESEARCH_PROTOCOL.md) | Experimental discipline |
| [Security policy](SECURITY.md) | Security scope and reporting |

## 📦 Releases and citation

- [Latest validated release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/latest)
- [Release history](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases)
- [Source archive](https://github.com/Kapilesh-T/jax-model-inference-benchmark/archive/refs/heads/main.zip)

**Software citation:** Kapilesh T. (2026, December 20). *JAX Model Inference Benchmark (v0.3.0)* [Educational software]. [GitHub release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.3.0). This is self-asserted educational software, not a peer-reviewed publication.

## Disclosure and limitations

Initial implementation and enhancements are AI-assisted. Independent review and reproduction are learning milestones. CPU smoke tests and experiment artifacts are tracked in Actions; full independent reproduction and NVIDIA GPU measurements remain pending.

---

<div align="center"><sub>Measure carefully · Reproduce honestly · State limitations</sub></div>


## Visual learning guide

The [visual learning notebook](docs/LEARNING_GUIDE.md) introduces array shapes, JAX transformations, JIT compilation, asynchronous dispatch, synchronization, benchmarking and adversarial robustness. Its diagrams are explanatory rather than captured execution traces. A PDF version is generated by the [learning-guide workflow](.github/workflows/learning-guide-pdf.yml); download the PDF from a successful workflow run's Artifacts section. The artifact has a limited retention period.
