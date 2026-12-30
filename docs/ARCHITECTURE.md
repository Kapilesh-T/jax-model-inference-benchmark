# Repository architecture

## Scope

This repository contains two related but distinct educational workstreams:

1. A synthetic dense-inference benchmark comparing NumPy, eager JAX and compiled JAX.
2. An offline digits-classifier experiment that evaluates bounded adversarial perturbations.

The local HTTP demo uses fixed synthetic weights. It is not a deployment of the trained digits classifier.

## High-level architecture

```mermaid
flowchart TD
    CLI[CLI: jax-benchmark / benchmark.py] --> BM[benchmark module]
    BM --> NP[NumPy backend]
    BM --> JE[JAX eager backend]
    BM --> JJ[JAX JIT backend]
    NP --> REF[float64 correctness reference]
    JE --> REF
    JJ --> REF
    BM --> R[JSON and CSV reports]

    REPRO[scripts/repro.sh] --> TRAIN[train_baseline.py]
    TRAIN --> MODEL[model.py]
    MODEL --> ART[artifact.py]
    ART --> EVAL[eval_robustness.py]
    EVAL --> ATK[attacks.py]
    ATK --> METRICS[per-seed robustness results]

    SERVE[serve.py / package serve module] --> HTTP[loopback HTTP demo]
    HTTP --> SYNTH[fixed synthetic weights]

    TESTS[pytest suite] --> CI[GitHub Actions]
    CI --> BM
    CI --> REPRO
    CI --> PKG[package and container validation]
```

## Component responsibilities

| Component | Responsibility | Boundary |
|---|---|---|
| `jax_model_inference_benchmark/benchmark.py` | Workload generation, backend timing, synchronization and report generation | Synthetic dense operation; timings depend on hardware and environment |
| `jax_model_inference_benchmark/inference.py` | Shared inference primitives | Not a production model-serving stack |
| `jax_model_inference_benchmark/model.py` | Small digits-classifier definition and inference | Toy 8×8 grayscale dataset and compact network |
| `jax_model_inference_benchmark/attacks.py` | FGSM/PGD perturbation routines | Documented white-box, untargeted L-infinity scope only |
| `jax_model_inference_benchmark/artifact.py` | Safe model artifact serialization/loading checks | Array-only artifact validation; trusted digest distribution remains important |
| `jax_model_inference_benchmark/serve.py` | Local HTTP demo implementation | Synthetic fixed weights, loopback-only and not production-ready |
| `scripts/train_baseline.py` | Train the educational classifier | Reproduction depends on pinned dependencies and recorded configuration |
| `scripts/eval_robustness.py` | Evaluate attacks and export results | Attack accuracy is not certified robustness |
| `scripts/repro.sh` | Reproduce tests, model and robustness outputs | CPU reproduction path; does not establish GPU performance |
| Top-level `benchmark.py`, `inference.py`, `serve.py` | Source-tree compatibility entry points | Wrappers around package code, not duplicate implementations |

## Execution flows

### CPU benchmark

1. The CLI validates dimensions and repeat count.
2. Deterministic float32 inputs are created.
3. NumPy, eager JAX and JIT JAX execute the same dense operation.
4. JAX results are synchronized before timing ends.
5. Outputs are checked against a float64 reference outside timed regions.
6. Raw samples, environment metadata and summary statistics are written to JSON/CSV.

### Robustness experiment

1. The reproduction script installs the hash-locked Python environment.
2. The baseline model is trained using the repository's documented split and configuration.
3. Model artifacts are serialized and validated through the artifact module.
4. FGSM/PGD perturbations are generated under the declared L-infinity and input-range constraints.
5. Per-seed metrics and machine-readable reports are retained for analysis.

### Local HTTP demo

The local endpoint accepts bounded JSON input and uses fixed synthetic weights. Its loopback binding, host checks, request limits and worker bounds are defensive demo controls, not a substitute for authentication, TLS, monitoring or a production server.

## Verification map

- `tests/` covers CLI behavior, inference, model behavior, HTTP handling, serving and related utilities.
- `.github/workflows/ci.yml` runs CPU tests, static checks, coverage, robustness reproduction, repeated CPU benchmarks, dependency audit and clean-container reproduction.
- `.github/workflows/package.yml` validates packaging and container/release paths.
- Results and workflow artifacts are evidence for specific commits and environments; they should not be generalized into universal performance or security claims.

## Key design constraints

- The supported and tested Python range is declared in `pyproject.toml`; current dependency pins target Python 3.12.
- CPU benchmark claims must identify the workload, environment, synchronization and repeat policy.
- GPU results must be measured on a compatible NVIDIA environment and recorded separately; external GPU references are not repository measurements.
- The toy adversarial experiment is not a complete ML security evaluation and does not establish certified robustness.
- The HTTP demo is not the trained-model deployment.

## Further reading

- [CLI reference](cli/README.md)
- [Developer guide](DEVELOPER_GUIDE.md)
- [Reproducibility](REPRODUCIBILITY.md)
- [Benchmark methodology](METHODOLOGY.md)
- [Robustness experiment](ROBUSTNESS.md)
- [Threat model](THREAT_MODEL.md)
- [Research protocol](RESEARCH_PROTOCOL.md)
- [Security policy](../SECURITY.md)
