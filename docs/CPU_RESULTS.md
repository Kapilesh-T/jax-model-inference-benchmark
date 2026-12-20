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

## Five fresh-process rc5 CPU runs — 18 December 2026 (pinned stack)

[CI run 50242011806](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50242011806), commit `d21bfdf8082fbcf2c764d96c4056104a772e1408`, Python 3.12.16, JAX 0.12.1, NumPy 2.5.5, CPU device `cpu:0`, float32, shape 128/256/128, 200 measured repetitions per backend per fresh process. BLAS/OMP thread environment set to one; JAX threads and shared-host clocks/load not fully controlled.

| Backend | Median of run medians (ms) | Minimum run median (ms) | Maximum run median (ms) |
|---|---:|---:|---:|
| NumPy | 0.0591385 | 0.0575820 | 0.0599970 |
| JAX eager | 0.0763790 | 0.0641000 | 0.0858975 |
| JAX JIT | 0.0554140 | 0.0547650 | 0.0691230 |

These numbers were transcribed from the downloaded artifact's `run-summary.json`; all 18 manifest-listed files passed SHA-256 verification. Artifact ID 17201424327; archive SHA-256 `b19466bd919f5e5f3f5ea801bcc1e385317f96d290039fc47e550731ed3a8c7c`. JIT's median-of-medians is lower in this particular experiment, but run ranges overlap and these short CPU timings are dispatch-sensitive. No universal ranking or GPU speedup is claimed. Earlier measurements remain historical, not pooled with rc5 or unreleased changes.

## Audit workload-size sweep — 20 December 2026 (unreleased source)

[CI run 50575100610](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50575100610), source commit `ca3e854068bb25a089065f8ec129d964eb4fe7c9`. Same runner and pinned JAX 0.12.1 / NumPy 2.5.5 for all three shapes, five fresh processes per shape. Default shape uses 200 samples per backend per run, larger shapes use 50; each reports median-of-run-medians. All 40 manifest-listed files in artifact 17344903718 passed SHA-256 verification; archive SHA-256 `9ab8f05b1b3d12fc7bac292dbb11e161614422a54c18237411bb7ca7b3059665`.

| Shape (batch/width/outputs) | NumPy median (ms) | JAX eager median (ms) | JAX JIT median (ms) | NumPy effective GFLOP/s | JAX eager effective GFLOP/s | JAX JIT effective GFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| 128/256/128 | 0.1027430 | 0.1475155 | 0.1210970 | 81.65 | 56.87 | 69.27 |
| 256/512/256 | 0.7450100 | 0.5339395 | 0.4785215 | 90.08 | 125.69 | 140.24 |
| 512/1024/512 | 5.6921975 | 3.4811625 | 3.3780705 | 94.32 | 154.22 | 158.93 |

Effective GFLOP/s uses the approximate dense-product operation count (2 × batch × width × outputs, excluding bias addition) divided by median elapsed time; not a hardware peak or roofline measurement. NumPy led for the smallest shape; JIT was faster for the two larger shapes, by about 1.56× and 1.69× versus NumPy respectively. These ratios describe that historical shared-runner experiment only. BLAS/OMP were limited to one thread but XLA CPU threading was not equivalently controlled, so the observed differences cannot be attributed to dispatch overhead or JIT alone. An independent re-audit on a one-vCPU machine did not reproduce a JIT advantage at 512/1024/512 (five runs); different hardware and threading make this an exploratory result, not a reproducible speedup claim. The updated CI confines each entire benchmark process to one logical CPU and records affinity and thread-related environment; see the latest CPU workflow artifact for matched-affinity results. The runner is shared; library threading, clocks, contention and hardware differ across workflows. No universal crossover, GPU result or causal proof about memory bandwidth is implied. The raw JSON and run summaries retain minimum and maximum run medians. Do not pool these measurements with historical rc5 data.

## Matched single-logical-CPU sweep — 20 December 2026 (re-audit)

[CPU CI run 50599117843](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50599117843), source commit `bff9ea458684a84f40e0131b964b4a4fb32dcc22`. Python 3.12.16, JAX/JAXlib 0.12.1, NumPy 2.5.5, AMD EPYC 9V74 shared runner. Four logical CPUs were visible in the host report, but each benchmark process was confined to CPU 0 before startup. All 15 JSON reports record affinity [0], one available logical CPU, BLAS/OMP/MKL/BLIS limits of 1, XLA_FLAGS unset and highest JAX matmul precision. Internal thread counts are not guaranteed identical. Five fresh processes per shape; 200 samples for default, 50 for the larger shapes.

Median of run medians in milliseconds, with min–max across five runs in parentheses:

| Shape (batch/width/outputs) | NumPy | JAX eager | JAX JIT | NumPy / JIT |
|---|---:|---:|---:|---:|
| 128/256/128 | 0.089100 (0.088929–0.090211) | 0.106436 (0.106180–0.107147) | 0.096511 (0.096370–0.096870) | 0.92× |
| 256/512/256 | 0.663199 (0.661492–0.666313) | 0.653910 (0.653408–0.654421) | 0.637810 (0.636819–0.640915) | 1.04× |
| 512/1024/512 | 5.184509 (5.133126–5.221233) | 4.954967 (4.942519–5.022489) | 4.913680 (4.877892–4.937571) | 1.06× |

Artifact ID 17354574375: ZIP SHA-256 `0f70363b570ef7f3b9cc51fb50f79eddaaf9f09c986ef0f5c19fea518048c658` matched GitHub's digest, and all 40 internal files listed in SHA256SUMS verified after download.

The historical 1.56× and 1.69× ratios did not persist in this matched-affinity experiment: at the larger shapes the measured advantage is only about 4% and 6%, and NumPy leads at the smallest shape. The experiment changed the runner and available CPU capacity, so it does not isolate which variable caused the difference. This is limited CPU evidence on a shared host, not an architectural speedup, statistical significance claim or GPU benchmark. Report the result regardless of which backend wins; do not pool it with earlier measurements.
