# Changelog

## Unreleased

- Add deterministic multi-restart PGD evaluation with per-example highest-loss selection; preserve the one-restart baseline by default.
- Add a beginner-friendly developer architecture guide and a reproducible research protocol separating inference performance from classifier robustness.
- Improve CLI diagnostics: invalid benchmark dimensions and repeat counts now produce concise argparse errors instead of Python tracebacks.
- Document the installed and source-tree CLI, argument bounds, output files, measurement semantics and interpretation limits.

## v0.3.0 — offline learning experiments

- Add a small seeded JAX digits classifier, offline FGSM and PGD robustness evaluation, and array-only checksummed model artifacts.
- Add generated HTTP validation cases, strict package type checking, extended lint and a one-command reproduction script.
- Keep the serving model synthetic, CPU-only benchmark claims scoped, and research dependencies development-only.

## v0.2.0 — CPU educational release

- Correct local HTTP security scope and release documentation.
- Support direct pytest invocation; compare every benchmark backend with a float64 reference.
- Add same-host workload-size sweeps, local Host validation and generic internal-error handling.
- Record checksum-verified rc5 CPU measurements separately from historical results.
- Run matched single-logical-CPU sweeps, record CPU affinity and thread/precision metadata, and report the measured limitations without claiming a universal speedup.
- Publish the 0.2.0 educational version only after the existing package, container, provenance and checksum gates succeed. See the release page for actual publication status.

## v0.2.0rc5 — published 18 December 2026

Published from commit [d21bfdf](https://github.com/Kapilesh-T/jax-model-inference-benchmark/commit/d21bfdf8082fbcf2c764d96c4056104a772e1408); [CPU checks](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50242011806) and [package publication](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50242011818) passed.

- Update JAX and jaxlib to 0.12.1, NumPy to 2.5.5, pytest to 9.2.0, Ruff to 0.17.7 and pip-audit to 2.10.1; lock new transitive dependencies and all candidate wheel hashes.
- Candidate compatibility [CI](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50241677156) passed 37 tests and the 90% coverage gate with 94% reported coverage; audit found no known vulnerabilities. The published rc5 subsequently passed its own same-commit checks (linked above).
- Bound HTTP workers and enforce a connection deadline; add concurrent-client, slow-client and truncated-request tests.
- Run five fresh CPU processes with 200 repetitions each. Pin both container bases by observed digest.
- Retain the current Chisel-based runtime: a simpler Debian Python image failed the strict scan with 49 HIGH findings and no fixed versions reported. No scan suppression was added.

## v0.2.0rc4 — published 18 December 2026

Published at commit [10fb892](https://github.com/Kapilesh-T/jax-model-inference-benchmark/commit/10fb892a51204fdf56c22ae81e48b9c6d3c49956); [package publication](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50239810094) verified wheel, sdist, image and provenance.

- Install a dedicated Python package namespace; retain source-tree wrappers for existing commands.
- Include requirements and test/support files in the source distribution, and test both distributions.
- Require build provenance and registry digest attestations; compare downloaded release bytes to the original CI manifest.
- Record intentional publication skips in workflow summaries; preserve historical tags.

- Separate backend initialization from workload placement; report repeat count and within-run IQR.
- Increase default warm samples to 200 and document fresh-process repetitions.
- Add HTTP nonfinite/invalid-UTF-8 and default-shape regression cases, a coverage gate, and version-independent prerelease metadata validation.
- Record attributed NVIDIA reference data separately from measured CPU results.

## v0.2.0rc3 (published 18 December 2026)

Published from commit [3b2e813](https://github.com/Kapilesh-T/jax-model-inference-benchmark/commit/3b2e813df0e2450f84625937c520159047d4e20c). [CPU checks](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50233432748) and [package checks](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50233432708) succeeded for that commit.

- Pin Python package build frontend/backend wheels by PyPI SHA-256 and build without network dependency resolution.
- Gate future Python prereleases on successful package, container and GHCR publication checks.
- Download published release assets and verify their SHA-256 checksums; record and verify GHCR image digests.
- Prepare experimental `v0.2.0rc3` without claiming independent GPU results.

- Harden HTTP request framing and malformed JSON handling; add regression tests.
- Commit Python 3.12 CPU dependency hashes and enforce locked installation in CI.
- Add branch coverage, dependency auditing and artifact checksum verification.
- Generate and verify CycloneDX SBOM and CI artifact checksums.
- Reject empty and duplicate Chisel package manifests before generating scanner inventory.
- Add contribution guidance and automated dependency update configuration.

[Latest CPU tests](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50002020147) and [package/container checks](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50002020151) completed successfully on 17 December 2026, before these inventory regression changes. GPU measurements and independent reproduction remain pending. That 17 December evidence predates the published rc3 commit above.

## v0.2.0rc2 (published 17 December 2026)

- Python wheel and source distribution are published from commit [2a08050](https://github.com/Kapilesh-T/jax-model-inference-benchmark/commit/2a08050a520fa1903ebbbba3c884417768cca3e3).
- The release assets are historical and differ from artifacts built at newer commits. Consult [release provenance](docs/RELEASE_0.2.0.md) before verifying their checksums.
- No NVIDIA GPU speedup or independent review is claimed.


## v0.1.0 (released)

- Configurable CPU inference benchmark with JSON/CSV reports.
- Local-only synthetic HTTP serving demo and integration tests.
- Mandatory dependency audit, linting and CI artifacts.
- Attributed external GPU reference evidence; no independent GPU measurements.
- MIT license and security scope.

[Published release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.1.0).
