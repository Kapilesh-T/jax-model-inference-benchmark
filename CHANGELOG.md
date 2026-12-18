# Changelog

## v0.2.0 (unreleased)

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

[Latest CPU tests](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50002020147) and [package/container checks](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50002020151) completed successfully on 17 December 2026, before these inventory regression changes. GPU measurements and independent reproduction remain pending. This section describes untagged ongoing development.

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
