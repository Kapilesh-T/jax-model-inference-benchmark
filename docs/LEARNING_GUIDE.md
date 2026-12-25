# Visual Learning Notebook: JAX Inference and ML Robustness

> **Audience:** beginner-to-intermediate Python/JAX learners.  
> **Goal:** understand the execution model, read the repository confidently, and learn to evaluate benchmark and robustness evidence without overclaiming.

This is a guided notebook-style document. Work through one section at a time: read the concept, inspect the code, run a small experiment, then write your own observation. Diagrams are explanatory, not screenshots of program execution.

## Learning route

| Stage | Study | Evidence of understanding |
|---|---|---|
| 1. Arrays | Shape, dtype, matrix multiplication | Predict output shapes without running code |
| 2. JAX | Pure functions, transformations, `jit` | Explain tracing and compilation |
| 3. Runtime | Dispatch, synchronization, device placement | Explain why timing needs synchronization |
| 4. Benchmarking | Correctness, warm-up, distributions | Produce a reproducible timing report |
| 5. ML security | Classifier, FGSM, PGD, threat model | Explain exactly what an attack result means |
| 6. Engineering | Tests, artifacts, CI, dependency locks | Submit a small tested change |

## 1. Array foundations: shape and dtype

A numerical array has values and metadata. Two properties are essential:

- **Shape:** the size of each dimension. For example, `(4, 3)` means four rows and three columns.
- **Dtype:** the representation used for values, such as `float32` or `int32`.

```python
import jax.numpy as jnp

x = jnp.ones((4, 3), dtype=jnp.float32)
print(x.shape)  # (4, 3)
print(x.dtype)  # float32
print(x.ndim)   # 2
```

For dense inference, an input matrix has shape `(batch, input_features)` and a weight matrix has shape `(input_features, output_features)`. Their product has shape `(batch, output_features)`.

```python
# X: (batch, input_features)
# W: (input_features, output_features)
Y = X @ W
# Y: (batch, output_features)
```

**Notebook check:** if X is `(16, 64)` and W is `(64, 32)`, Y is `(16, 32)`. The inner dimensions must match.

## 2. Pure functions and JAX transformations

JAX is an array-computing library with transformations such as just-in-time compilation (`jit`), automatic differentiation (`grad`) and vectorisation (`vmap`). This repository mainly uses JAX arrays and JIT for the inference benchmark.

JAX transformations work best when the function is explicit about inputs and outputs. A pure function avoids hidden state changes and returns the same output for the same inputs.

```python
import jax
import jax.numpy as jnp

def dense_inference(x, weights):
    return jnp.tanh(x @ weights)

compiled_inference = jax.jit(dense_inference)
```

### What JIT does

Conceptually, JAX traces the function using abstract input information, lowers the computation, compiles it for a backend, and executes the compiled program. Compatible later calls can reuse the compiled executable.

![JAX execution lifecycle](assets/visuals/jax-execution-lifecycle.svg)

The first call may include tracing and compilation. Later calls may reuse compiled code. Changing shapes, dtypes, static arguments or backend can require another compilation. **JIT does not guarantee every workload becomes faster**; small workloads can be dominated by dispatch or compilation overhead.

**Notebook check:** explain why first-call latency and steady-state latency should be reported separately.

## 3. Dispatch, synchronization and device execution

Some JAX operations can be dispatched asynchronously. A Python call may return before the device has completed the calculation. Stopping a timer immediately after dispatch can measure submission overhead rather than completed computation.

```python
import time

start = time.perf_counter()
result = compiled_inference(x, weights)
result.block_until_ready()
elapsed_seconds = time.perf_counter() - start
```

`block_until_ready()` waits for the result. The repository synchronizes timed JAX results so measured latency includes completion of the operation.

Device placement is also part of the experiment. Record the actual device and backend. Do not describe a CPU result as a GPU result. A compatible NVIDIA environment requires a JAX installation matched to the CUDA and driver stack; the CPU lockfile must not be reused blindly for CUDA.

## 4. Benchmark design: correctness before speed

The repository compares three implementations of the same synthetic dense workload:

1. NumPy.
2. Eager JAX.
3. Compiled JAX.

The benchmark checks numerical correctness against a higher-precision reference before interpreting timing. A fast but incorrect implementation is not a successful benchmark result.

![Benchmark lifecycle](assets/visuals/benchmark-lifecycle.svg)

A careful timing protocol:

1. Generate deterministic inputs and record shape/dtype.
2. Initialize the backend and place inputs.
3. Compile or warm up separately from steady-state timing.
4. Check correctness outside timed regions.
5. Collect repeated measurements.
6. Synchronize JAX results for each timed invocation.
7. Preserve raw samples and report summary statistics.
8. Record software, operating system and hardware metadata.

### Latency statistics

- **Median:** central observation; less sensitive than the mean to occasional outliers.
- **p95:** a high-percentile latency showing slower-tail behavior.
- **IQR:** 75th percentile minus 25th percentile; describes the middle spread.
- **Throughput:** completed work divided by elapsed time, meaningful only when workload and timing boundaries are defined consistently.

Do not claim a universal speedup from one run. Shared CI runners are useful for automated checks and repeatability smoke tests, not controlled hardware rankings.

## 5. Model and adversarial robustness concepts

The separate ML-security experiment uses the scikit-learn digits dataset. Each sample is an 8×8 image represented as 64 input features. The documented dense classifier has a 64 → 32 → 10 architecture.

An adversarial example is an input deliberately perturbed to make a model predict incorrectly. In this repository, the documented probes are untargeted and constrained by an L-infinity perturbation budget. Inputs are clipped to the normalized range `[0, 1]`.

### FGSM: one gradient-based step

Fast Gradient Sign Method uses the sign of the loss gradient with respect to the input to construct a perturbation.

```python
x_adv = x + epsilon * sign(gradient_of_loss_wrt_x)
x_adv = clip(x_adv, 0.0, 1.0)
```

### PGD: iterative projected updates

Projected Gradient Descent repeats gradient-based updates. After each update, the candidate is projected back into the allowed L-infinity region around the original input and clipped to the valid input range.

```python
x_adv = random_start_within_epsilon_ball(x)
for step in range(num_steps):
    x_adv = gradient_update(x_adv)
    x_adv = project_to_linf_ball(x_adv, x, epsilon)
    x_adv = clip(x_adv, 0.0, 1.0)
```

### Why multiple restarts?

A random-start attack can depend on its initial point. Multiple restarts run the attack from several allowed starts and retain the per-example candidate with the highest loss. This is a stronger empirical search than one start, but it is **not a mathematical certificate** of worst-case robustness.

### Threat-model checklist

- Attacker knowledge: white-box or black-box?
- Goal: targeted or untargeted?
- Constraint: which norm and epsilon?
- Data: which held-out split and how many examples?
- Optimisation: steps, step size and restart count?
- Reproducibility: which seeds and software versions?
- Validation: are perturbation bounds and input clipping tested?

**Interpretation boundary:** accuracy under FGSM/PGD is empirical robustness for the specific model, dataset, attack implementation and budget. It is not certified robustness or a complete ML security audit.

## 6. Reproducibility record

For every experiment, record:

- Git commit SHA and working-tree state.
- UTC timestamp and exact command.
- Python, JAX, NumPy and other dependency versions.
- OS/kernel, CPU, GPU and driver (or explicitly “not used”).
- Dataset source/version, split and random seeds.
- Model architecture and training settings.
- Attack method, epsilon, steps, step size and restarts.
- Batch size, evaluation count and raw per-run metrics.
- Failed runs, exclusions and deviations from the plan.

Do not replace raw data with only a chart or mean. Keep the report, analysis script and configuration together. Include negative or inconclusive results.

## 7. Repository map

| Path | Responsibility |
|---|---|
| `jax_model_inference_benchmark/benchmark.py` | Benchmark CLI and orchestration |
| `jax_model_inference_benchmark/inference.py` | Shared inference operation |
| `jax_model_inference_benchmark/model.py` | Classifier and model operations |
| `jax_model_inference_benchmark/attacks.py` | Bounded FGSM and PGD |
| `jax_model_inference_benchmark/artifact.py` | Model artifact serialization and validation |
| `scripts/train_baseline.py` | Train the small classifier |
| `scripts/eval_robustness.py` | Run robustness evaluation |
| `scripts/compare_metrics.py` | Compare report metrics/configuration |
| `tests/` | Regression and behavior tests |
| `.github/workflows/` | Automated checks and packaging |

Read [the developer guide](DEVELOPER_GUIDE.md), [methodology](METHODOLOGY.md), [threat model](THREAT_MODEL.md), [robustness report](ROBUSTNESS.md), and [reproducibility guide](REPRODUCIBILITY.md) for implementation-specific details.

## 8. Local environment and safe workflow

The repository documents a tested development environment of Python 3.12 on Linux x86_64. Use an isolated virtual environment and the committed hash-locked dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python -m pip check
python -m pytest -q
```

For the complete reproduction workflow, consult [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and `bash scripts/repro.sh`. Platform-specific lockfiles should not be silently reused on an untested platform.

Safe contribution sequence:

1. Read the implementation and its tests.
2. Change one behavior at a time.
3. Add a test that would fail before the fix.
4. Run focused tests, then the full checks.
5. Inspect the diff for generated files, secrets and unrelated changes.
6. Document commands, actual results and limitations in the pull request.

Never commit tokens, private datasets, virtual environments, local caches or personal information.

## 9. Practical exercises

### Exercise A — shape reasoning
Predict the output shape for an input `(8, 64)` multiplied by weights `(64, 32)`. Explain why the inner dimensions must match.

### Exercise B — JIT timing
Write a small pure matrix function. Measure the first compiled call separately, warm up, then collect at least 30 synchronized steady-state samples. Report median and p95 and preserve raw values.

### Exercise C — numerical correctness
Use one fixed input for NumPy and JAX. Compare outputs with a documented tolerance. Record dtype and shapes.

### Exercise D — threat model
Before running PGD, state attacker knowledge, epsilon, steps, restarts, clipping range, test split and seeds.

### Exercise E — evidence quality
Write one hypothesis before an experiment. Name the independent variable, primary metric, controls and limitations. After running, state only what the evidence supports.

## 10. Learning milestones and honesty

A learner should be able to explain train/test separation, logits, cross-entropy, gradients, model parameters versus input features, FGSM versus PGD, and why epsilon-zero evaluation should agree with clean evaluation.

The repository contains AI-assisted implementation and documentation. Reading this guide is not proof of independent mastery. Reproduce the work, keep your own notes, explain the code live, and clearly distinguish your independent contributions from AI-assisted work.

The project does **not** establish universal JIT speedups, measured GPU performance on untested hardware, production serving security, certified robustness, or peer-reviewed research novelty.
