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


## Architectural layers and dependency direction

The repository has three deliberately separate execution domains. They share packaging, quality gates and documentation, but their metrics must not be mixed.

```mermaid
flowchart TB
  subgraph User["User interfaces"]
    CLI["jax-benchmark CLI"]
    REPRO["scripts/repro.sh"]
    DEMO["Local HTTP demo"]
  end
  subgraph Core["Python package"]
    BM["benchmark.py"]
    INF["inference.py"]
    MODEL["model.py"]
    ATTACK["attacks.py"]
    ART["artifact.py"]
    SERVE["serve.py"]
  end
  subgraph Evidence["Outputs and evidence"]
    BENCH["Benchmark JSON / CSV"]
    ROBUST["Per-seed robustness reports"]
    HTTP["Synthetic prediction response"]
  end
  CLI --> BM
  BM --> INF
  BM --> BENCH
  REPRO --> MODEL
  MODEL --> ART
  REPRO --> ATTACK
  ATTACK --> ROBUST
  DEMO --> SERVE
  SERVE --> INF
  SERVE --> HTTP
```

### Domain boundaries

| Domain | Owns | Must not be interpreted as |
|---|---|---|
| Synthetic inference benchmark | NumPy/eager-JAX/JIT timing, synchronization, correctness reference and machine metadata | A measurement of the digits classifier or a universal hardware ranking |
| Offline robustness experiment | Training configuration, model artifacts, FGSM/PGD evaluation and per-seed results | A production ML security assessment, certified robustness or independent scientific replication |
| Local HTTP demonstration | Bounded loopback request handling over fixed synthetic weights | A deployment endpoint for the trained digits model or a production serving stack |
| Engineering controls | Tests, lint/type checks, dependency locks, packaging, container scan and attestations | Proof that every deployment environment is secure |

## Module contracts and dependency direction

- CLI wrappers should remain thin and delegate to package entry points.
- `benchmark.py` owns workload orchestration and report formatting; shared numerical inference belongs in `inference.py`.
- `model.py` owns the toy classifier definition; `attacks.py` owns perturbation generation and constraints.
- `artifact.py` owns serialization and structural validation. A digest verifies bytes only when the expected digest is obtained through a trusted channel; it does not authenticate an arbitrary artifact by itself.
- `serve.py` owns HTTP parsing, request bounds and local transport policy. It must not silently become a route to the trained robustness model.
- Scripts orchestrate reproducible experiments; tests verify module contracts. Avoid copying package implementations into top-level compatibility wrappers.

Keep dependencies flowing from interfaces/orchestration toward the package primitives. Core numerical modules should not depend on the HTTP server, CI environment or documentation tooling.

## Data and trust boundaries

| Boundary | Validation / control | Residual limitation |
|---|---|---|
| CLI arguments → benchmark | Positive bounded dimensions/repeats; deterministic inputs | Timings remain hardware, runtime and contention dependent |
| JAX execution → measurements | Warm-up, explicit synchronization, correctness check against float64 reference | Does not make shared CI hardware a controlled benchmark laboratory |
| Model artifact → loader | Array-only format, shape/type/finite checks and expected digest | A hash from an untrusted source is not authenticity |
| Attack routine → robustness report | Norm/range constraints, deterministic seed streams and machine-readable output | Tested attack family and dataset remain narrow |
| HTTP client → local demo | Loopback binding, Host allowlist, JSON/content-length checks, body and worker limits | No authentication, TLS, rate limiting or guarantee of compute cancellation |

## Evidence and test traceability

| Change area | Required verification |
|---|---|
| Numerical inference or benchmark timing | Focused inference tests, full CPU suite, correctness reference, report-schema review and repeated-run artifact |
| Model or attack implementation | Model/attack regression tests, norm/range checks, deterministic reproduction and report/hash review |
| Artifact loading | Valid, malformed and tampered artifact tests; preserve trusted-digest assumptions |
| HTTP handler | Request framing, size/type/value validation, slow-client, worker-bound, Host and generic-error tests |
| Packaging or CLI entry points | Wheel and sdist validation, installed-wheel smoke test outside the source tree, CLI compatibility |
| Dependency or container changes | Hash-lock validation, pip audit, container build/run and vulnerability scan |

A CI pass is commit- and environment-specific. It does not replace external reproduction, security review or independent measurement.

## Change and compatibility rules

1. Preserve the CLI interface and installed entry point unless a deliberate breaking change is documented.
2. Preserve JSON/CSV report fields; version the output schema before incompatible changes.
3. Keep benchmark timing regions free of correctness checks and report generation.
4. Keep the HTTP demo synthetic, loopback-only and explicitly non-production.
5. Do not label a result GPU-backed without device metadata and a reproducible run on compatible hardware.
6. Keep robustness claims limited to the declared dataset, model, attack, seeds and protocol.
7. Update this document whenever module ownership, data flow, trust boundaries or release gates change.
