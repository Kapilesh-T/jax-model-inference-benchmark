# Experimental methodology

Use matched float32 inputs and deterministic seed 42. Compare NumPy, eager JAX and JIT outputs against a separately computed float64 reference outside timed regions; use highest JAX matmul precision. This is deliberately accuracy-oriented; on GPUs it may disallow faster reduced-precision modes (for example TF32) depending on backend and hardware. Any GPU experiment must record that setting and compare accuracy as well as latency; no default-precision GPU ranking is implied. Time JAX device discovery and a tiny synchronized placement as backend initialization; then time synchronized workload placement and JIT lowering/compilation separately. On a CPU backend, placement is not a host-to-GPU transfer. Initialization is an observed interval and may be near zero if the process already initialized JAX. Synchronize outputs and warm each backend before measuring. Report median, p95, IQR and rows per second; retain raw samples. Use 200 or more samples for exploratory comparisons; these within-process statistics do not quantify between-process uncertainty. CPU and GPU results are not interchangeable. Record hardware, driver, package versions, thread settings and workload. Repeat in fresh processes and report variability. CI runner results are smoke-test evidence, not controlled hardware comparisons.

Reference: https://docs.jax.dev/en/latest/benchmarking.html

## Fresh-process repetition

On Linux, from the configured environment, run the same workload at least five times in fresh processes with equal CPU availability:

```sh
cpu="$(python -c 'import os; print(min(os.sched_getaffinity(0)))')"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 JAX_PLATFORMS=cpu
for run in 1 2 3 4 5; do
  taskset -c "$cpu" python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 200 --output "results/run-$run"
done
```

Report the median and min/max (or IQR) of the five run medians for each backend. Do not pick only the fastest result. Keep software versions and hardware fixed, document whether CPU thread counts and GPU clocks were controlled, and do not mix different devices. No fresh-process experiment is claimed merely by documenting this procedure.

## Default-shape correctness check

The larger regression case uses a float64 reference for a float32 matrix product and bias add. It retains the original strict small-shape tests. In highest JAX matmul precision, a conservative round-to-nearest forward-error bound is gamma_n times (abs(x) @ abs(w) + abs(b)), where n = 2K + 1 and gamma_n = n*u/(1-n*u), with u = float32 machine epsilon / 2. The test also enforces the benchmark's existing 1e-3 absolute/relative agreement threshold. This bound assumes ordinary FP32 arithmetic and finite normal inputs; it does not establish reduced-precision GPU accuracy.

The CI workflow runs this five-process experiment with BLAS/OMP thread environment variables set to one. It chooses one allowed logical CPU from the Linux process affinity mask and launches each benchmark using `taskset -c`, so NumPy and XLA have the same available logical CPU. Each JSON includes system logical CPU count, available CPU affinity, BLAS/OpenMP and XLA-related environment variables (null when unset), and precision. Raw samples, CPU information and `run-summary.json` are retained. Affinity constrains where the process and inherited threads can run; it does not prove equal internal thread counts. Shared-host contention, CPU clocks and physical-core sharing are not fully controlled. This is a repeatability check, not a definitive performance ranking.

## Workload-size sweep

CI runs each of the shapes 256/512/256 and 512/1024/512 in five fresh processes, 50 measured repetitions per backend per process, with the same thread environment. The default 128/256/128 five-process experiment remains separate. Each shape has its own raw reports and run summary; never pool durations for different workloads. These sizes fit within the existing dimension cap (2048). For a dense product, approximate effective GFLOP/s as `2 * batch * width * outputs / (median_ms * 1e6)` (excluding bias additions). Compare latency, effective arithmetic throughput and compile/placement overhead per shape; a crossover, if any, is specific to the measured hardware. A true roofline analysis also requires measured memory bandwidth and peak compute data, which this CI smoke experiment does not establish.
