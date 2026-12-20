# Reproducing the CPU benchmark and Python distribution

The Python and package workflows use **Python 3.12 on Ubuntu Linux**. To run locally in a disposable virtual environment:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python -m pip check
python -m pytest -q
python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 200 --output results
```

To build the **same version of the build toolchain used by CI**, run:

```sh
python -m pip install --require-hashes --only-binary=:all: --no-deps -r requirements-build-lock.txt
python -m pip check
python -m build --no-isolation
(cd dist && sha256sum *.whl *.tar.gz)
```

The separate build lock pins `build`, `pyproject-hooks`, `setuptools` and `wheel` by PyPI SHA-256 hash. Runtime and test dependencies (including `packaging`) are independently pinned by `requirements-lock.txt`. `--no-isolation` prevents the build frontend from implicitly downloading newer build dependencies. This constrains but does not fully reproduce the runner OS, Python patch release or timestamps.

Choose a successful [CPU Actions run](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml) and download its `cpu-benchmark` artifact. Verify `SHA256SUMS` against the downloaded `benchmark.json`, `benchmark.csv`, `coverage.xml`, `sbom.cdx.json`, and environment lock. Record CPU model, thread settings, exact installed versions and run-to-run variability. CI shared-runner timing is not a controlled hardware comparison.

The container uses digest-pinned Ubuntu/Canonical base images, with digests observed in the successful rc4 CI build. Build-time apt security updates intentionally vary to obtain available fixes, so a rebuild is not byte-reproducible. Digest pins anchor the base images, not the mutable apt repository; exact published-image retrieval requires the recorded registry digest. Refresh base digests only with smoke tests and a strict vulnerability scan; the retained Chisel inventory and removal of unused Pebble are explicit, not scanner suppressions. The GHCR publication workflow records the **exact published manifest digest** in a `ghcr-image-provenance` artifact and checks the digest against the remote registry. To inspect a published image, use the recorded commit tag or its `sha256` digest; rebuilding from the same source may produce different bytes. The Python release workflow must pass container, package, and GHCR gates before publishing; it downloads its own published assets and validates their SHA-256 checksums.

Independent GPU measurements and external technical review have **not** been performed.


## Container alternative evaluated

A conventional `python:3.12-slim-trixie` build with apt security upgrades and the same runtime lock passed its smoke test but failed [the strict Trivy gate](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50241617780): 49 HIGH findings, none with a fixed version in the report. Downloaded scan artifact ID 17202435877, SHA-256 `d95b5379621128f58083d6cf3db0e2bf3daa12487e850a17d13000231503b414`. The simpler candidate was not merged. Retain the tested, digest-pinned Chisel runtime rather than waive vulnerability findings. Apt package updates and scanner databases remain time-dependent.

## Trained-model experiment

On Linux x86_64 with Python 3.12, run `bash scripts/repro.sh` from the repository root. This creates a virtual environment, installs the committed hash-locked development dependencies, runs lint, strict package type checking, tests, coverage, a CPU benchmark, training and the full robustness experiment. It fails if per-seed measured accuracy differs by more than 0.02 absolute from the recorded reference or if epsilon-zero differs from clean accuracy. The comparator also verifies matching threat model and perturbation norm, nonempty trials, unique seeds, and that each summary mean and population standard deviation agrees with the corresponding per-seed values. These are consistency checks, not proof of authenticity. Benchmark latency is not a golden value. Development additions are pinned to verified Linux x86_64 wheel hashes; other platforms need a separately verified lock. The runtime lock is unchanged.

The CI mode uses dependencies already installed in the fresh Ubuntu runner; it skips duplicate coverage execution. A separate CI job runs the full script in a pinned, fresh Ubuntu container with the source mounted read-only and copied into disposable storage. This is not proof of independent reproduction or identical behavior on different hardware.
