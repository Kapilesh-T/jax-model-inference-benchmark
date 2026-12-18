# Experimental methodology

Use matched float32 inputs and deterministic seed 42. Time JAX device discovery and a tiny synchronized placement as backend initialization; then time synchronized workload placement and JIT lowering/compilation separately. On a CPU backend, placement is not a host-to-GPU transfer. Initialization is an observed interval and may be near zero if the process already initialized JAX. Synchronize outputs and warm each backend before measuring. Report median, p95, IQR and rows per second; retain raw samples. Use 200 or more samples for exploratory comparisons; these within-process statistics do not quantify between-process uncertainty. CPU and GPU results are not interchangeable. Record hardware, driver, package versions, thread settings and workload. Repeat in fresh processes and report variability. CI runner results are smoke-test evidence, not controlled hardware comparisons.

Reference: https://docs.jax.dev/en/latest/benchmarking.html

## Fresh-process repetition

From the configured environment, run the same workload at least five times in fresh processes:

```sh
for run in 1 2 3 4 5; do
  python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 200 --output "results/run-$run"
done
```

Report the median and min/max (or IQR) of the five run medians for each backend. Do not pick only the fastest result. Keep software versions and hardware fixed, document whether CPU thread counts and GPU clocks were controlled, and do not mix different devices. No fresh-process experiment is claimed merely by documenting this procedure.
