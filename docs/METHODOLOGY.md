# Experimental methodology

Use matched float32 inputs and deterministic seed 42. Measure device transfer and JIT lowering/compilation separately. Synchronize outputs and warm each backend before measuring. Report median, p95 and rows per second; retain raw samples. CPU and GPU results are not interchangeable. Record hardware, driver, package versions, thread settings and workload. Repeat in fresh processes and report variability. CI runner results are smoke-test evidence, not controlled hardware comparisons.

Reference: https://docs.jax.dev/en/latest/benchmarking.html
