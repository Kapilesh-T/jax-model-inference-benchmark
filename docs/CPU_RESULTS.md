# Verified CPU smoke benchmark

Source: [CI run 49715958496](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/49715958496), December 16, 2026, commit 02ce6489a032e33053c0ef4101771b621c986fce. 19 tests passed. Device TFRT_CPU_0; default shape 128/256/128, float32, 20 repeats.

| Backend | Median ms | P95 ms | Rows/s |
|---|---:|---:|---:|
| NumPy | 0.0648715 | 0.3333755 | 1973131 |
| JAX eager | 0.1491485 | 0.2345605 | 858205 |
| JAX JIT | 0.1370575 | 0.15952275 | 933915 |

Historical first device-placement interval 13.685356 ms (includes possible JAX backend initialization, so not a clean transfer measurement); compilation 29.680752 ms. NumPy had the lowest median only in this run; JIT had lower p95. Rankings can change across fresh processes. The current benchmark separates backend initialization and placement, and defaults to 200 samples. These historical numbers are preserved rather than relabeled as new measurements. Shared CI hardware and a single run limit inference. Results transcribed from actual job logs, not a local or GPU experiment. Raw artifact ID 16962111311.


## Five fresh-process CPU runs — 18 December 2026

[CI run 50241110205](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50241110205), source commit `b42d22b0b6353566a75def2fa3df79557f00475e`. JAX 0.4.38, NumPy 2.2.6, float32, shape 128/256/128, 200 repeats per backend per run. BLAS and OpenMP environment thread settings were 1; JAX threads and shared-host load/clocks were not fully controlled.

| Backend | Median of run medians (ms) | Minimum run median (ms) | Maximum run median (ms) |
|---|---:|---:|---:|
| NumPy | 0.0588845 | 0.0571270 | 0.0596435 |
| JAX eager | 0.0899740 | 0.0879350 | 0.0940430 |
| JAX JIT | 0.0849140 | 0.0816530 | 0.0865120 |

These are measured CPU results from the shared runner, not GPU results or universal backend rankings. All 18 internal files in the downloaded artifact (ID 17202260674) matched their manifest; archive SHA-256 `5328a1d74d07541ae34d34e93131b545bb0218996d1dd4d3364e8301c0bd301a`. Later dependency updates use different software versions; do not pool these results with the new version's data.
