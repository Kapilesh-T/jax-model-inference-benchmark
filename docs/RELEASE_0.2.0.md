# v0.2.0 release and historical prerelease provenance

## Version 0.2.0

The versioned release incorporates the post-rc5 security, regression and benchmarking changes, including the matched single-logical-CPU sweep. The pre-release-update main commit `8c6e560d99f033ac8784321600038dc45eb5e131` passed [CPU checks](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50599554452) and [package, container, GHCR and provenance checks](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50599554512); those are evidence for that commit only. The release workflow reruns its release gates on the new tagged commit. Check the [latest release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/latest) and its associated Actions run for exact published files, digest and verification. Previous rc tags remain unchanged. The project is a CPU-validated experimental synthetic benchmark, not production model infrastructure.

## Published v0.2.0rc5

The [rc5 prerelease](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.2.0rc5) was published on December 18, 2026 from commit `d21bfdf8082fbcf2c764d96c4056104a772e1408`. The [CPU workflow](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50242011806) passed 37 tests, reported 94% coverage, and completed the dependency audit and five-run benchmark. The [package workflow](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50242011818) completed the package, container, GHCR publication and Python prerelease jobs, including download and checksum comparison of the published assets.

The commit-tagged registry image digest in the publication log was `sha256:f75613cbdba88e79d7ceb40694d477cdfff3394aed7c22aff1f6026194c83009`. [Container provenance](https://github.com/Kapilesh-T/jax-model-inference-benchmark/attestations/83308543). These are point-in-time checks for the published commit, not current main, a security guarantee or a GPU experiment.

## Published v0.2.0rc4

The [rc4 prerelease](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.2.0rc4) was published at commit `10fb892a51204fdf56c22ae81e48b9c6d3c49956` on December 18, 2026. [Package run 50239810094](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50239810094) completed all four jobs; it verified build attestations, GHCR image provenance, and original-manifest checksum comparisons after downloading the published distributions.

The package workflow now tests the source distribution and installed wheel outside the checkout, uses the dedicated Python namespace, and requires signed GitHub Actions build provenance for both distributions and the GHCR image digest before publishing. Published files are compared against the prepublication CI manifest. The preceding run records successful rc4 publication checks; this workflow description does not establish results for any later commit. Inspect the corresponding workflow and release page for each version. Historical rc3 assets are unchanged.

## Published prerelease: v0.2.0rc3

[v0.2.0rc3](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.2.0rc3) was published on 18 December 2026 at commit `3b2e813df0e2450f84625937c520159047d4e20c`. The [package run 50233432708](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50233432708) successfully validated the wheel, container and registry digest, and re-downloaded the release assets for checksum validation.

| Published asset | GitHub SHA-256 |
| --- | --- |
| Wheel | `7592da554b74f4a9af838be41740eb247a92db034d49108b4b059db92e5c9aa2` |
| Source distribution | `1563ce5e0bec237900d77920f216d0c44d1005cadf82d4b1dddb8f8a8d26ec11` |
| SHA256SUMS | `2590011741d1fb60862532a18c5d1cb1cc6120868037de4befda8c0c68088602` |

The registry-reported commit-tagged GHCR digest was `sha256:603cafcec66e046d149acc9663bb0764dd82debf1a33e5d3f9eb63193db7e411`. These are historical assets, not builds of later main commits. Checksums and digest validation are not cryptographic signer identity or an independent security certification.

The tagged Python distribution is published only after CPU package validation, hash-locked build-tool installation, successful high/critical container vulnerability gates, and GHCR publication. The workflow then downloads GitHub release assets and validates their SHA-256 checksums. It separately verifies the registry-reported GHCR image digest and uploads a `ghcr-image-provenance` artifact. Inspect [releases](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases) and [package CI](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/package.yml) for subsequent publication evidence.

Build inputs remain partially platform-dependent: Ubuntu base images, apt packages, and Python patch versions are not fixed by a reproducible image recipe. Pinning build wheels does not make the entire container deterministic. External GPU results and independent review are excluded.

## Historical prerelease: v0.2.0rc2

The [v0.2.0rc2 prerelease](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.2.0rc2) was published on 17 December 2026 from tag/commit `2a08050a520fa1903ebbbba3c884417768cca3e3`. It is **not** a release of the later main-branch commit `c083f456955403cef20dcef0a5a47ccc96ae4ba9`.

GitHub-reported SHA-256 hashes of the published release assets:

| Release asset | SHA-256 |
| --- | --- |
| `jax_model_inference_benchmark-0.2.0rc2-py3-none-any.whl` | `40b3c3870e760488b14c2121f60393680c33235b1d240408485f8aef97859a7d` |
| `jax_model_inference_benchmark-0.2.0rc2.tar.gz` | `45bc14e91f9dafc7524e68e377dada93cbf80047370a463f69181b8c1de4d34e` |
| `SHA256SUMS` | `60b77ac7f127837293b972f6e97918c8a5faf83d18c5820b7be06ee7f65fc899` |

Do not compare the published rc2 checksums against files built from later commits. The [17 December package workflow](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50002020151) successfully built and independently hashed its own wheel (`70504c673388deb80d933e1047851bb2877131520b0280cb1c04c3e902a64a51`) and source distribution (`e9d1a380314d7a1d526a1e09fdb7051ade340e2ff735ef69b3fbd42d5b68f305`). Their differences reflect separate build inputs; they are not proof of release tampering.

The same workflow reports successful CPU container execution, high/critical Trivy gating, and GHCR publication. The downloaded Trivy JSON artifact dated 17 December 2026 lists **zero HIGH/CRITICAL findings in the scan's included inventories**, not zero possible vulnerabilities. The [CPU workflow](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50002020147) generated a CycloneDX SBOM and a checksummed benchmark report.

For a future release, build and audit at one fixed commit, verify the exact downloaded release bytes against their SHA-256 digests, and preserve immutable tag-to-artifact provenance. Do not replace historical release assets to make checksums match a later build.

References: [pip secure installs](https://pip.pypa.io/en/stable/topics/secure-installs/), [JAX installation](https://docs.jax.dev/en/latest/installation.html), [JAX benchmarking](https://docs.jax.dev/en/latest/benchmarking.html).

Independent GPU experiments and external reviewer validation remain pending. This is an educational synthetic benchmark, not production model infrastructure.
