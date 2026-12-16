# JAX Model Inference Benchmark

An educational project aligned with the Google Developers × NVIDIA learning badge **Scale and Serve JAX Models on NVIDIA GPUs**.

## Status
Initial AI-assisted implementation; independent learner validation and GPU experiments pending.

## Run locally

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python benchmark.py
python -m pytest -q
```

The benchmark compares NumPy, eager JAX and JIT-compiled JAX on a synthetic dense inference workload. It reports median warm execution latency, excluding compilation and input transfers. JAX outputs are synchronized before timing ends. No measured results are claimed here. CPU/GPU comparisons require separately documented hardware and equivalent workloads. Model serving is a future milestone.

## Learning goals
- Numerical arrays and model inference
- JIT compilation and asynchronous execution
- Reproducible measurement and numerical correctness
- Future GPU experiments and model serving

## Disclosure
Initial code and documentation were generated with AI assistance. Independent implementation, review and experimental validation remain learning milestones.
