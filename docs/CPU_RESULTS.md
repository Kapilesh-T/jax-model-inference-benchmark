# Verified CPU smoke benchmark

Source: [CI run 49715958496](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/49715958496), December 16, 2026, commit 02ce6489a032e33053c0ef4101771b621c986fce. 19 tests passed. Device TFRT_CPU_0; default shape 128/256/128, float32, 20 repeats.

| Backend | Median ms | P95 ms | Rows/s |
|---|---:|---:|---:|
| NumPy | 0.0648715 | 0.3333755 | 1973131 |
| JAX eager | 0.1491485 | 0.2345605 | 858205 |
| JAX JIT | 0.1370575 | 0.15952275 | 933915 |

Historical first device-placement interval 13.685356 ms (includes possible JAX backend initialization, so not a clean transfer measurement); compilation 29.680752 ms. NumPy had the lowest median only in this run; JIT had lower p95. Rankings can change across fresh processes. The current benchmark separates backend initialization and placement, and defaults to 200 samples. These historical numbers are preserved rather than relabeled as new measurements. Shared CI hardware and a single run limit inference. Results transcribed from actual job logs, not a local or GPU experiment. Raw artifact ID 16962111311.
