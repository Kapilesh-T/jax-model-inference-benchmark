# Changelog

## v0.2.0 (unreleased)

- Harden HTTP request framing and malformed JSON handling; add regression tests.
- Commit Python 3.12 CPU dependency hashes and enforce locked installation in CI.
- Add branch coverage, dependency auditing and artifact checksum verification.
- Configure CycloneDX SBOM generation; execution verification pending.
- Add contribution guidance and automated dependency update configuration.

[Successful locked-dependency CI](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/49802585433). GPU measurements and independent reproduction remain pending. Publication requires successful release-candidate checks.

## v0.1.0 (released)

- Configurable CPU inference benchmark with JSON/CSV reports.
- Local-only synthetic HTTP serving demo and integration tests.
- Mandatory dependency audit, linting and CI artifacts.
- Attributed external GPU reference evidence; no independent GPU measurements.
- MIT license and security scope.

[Published release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.1.0).
