# Local inference threat model

Scope: synthetic model, loopback HTTP, at most four request workers. Assets: availability, input integrity and local environment.

| Threat | Control | Residual risk |
|---|---|---|
| Oversized or malformed input | 4096-byte body limit, framing and JSON validation | Header parser is Python's standard library |
| Invalid numeric input | Shape, type, magnitude and finite checks | No semantic model validation |
| Slow or excess clients | Connection-wide five-second socket shutdown timer; bounded workers; excess connections closed | Cannot preempt native JAX inference; no rate limit |
| Network exposure and browser DNS rebinding | Loopback binding and exact local Host allowlist (with actual bound port) | Local processes can still access the endpoint; no authentication or application-level rate limit |
| Dependency compromise | Hash locks, mandatory pip-audit | Unknown vulnerabilities remain |

The demo warms its synthetic model before accepting requests. It is not a production HTTP server. The deadline closes socket I/O, not a guarantee of compute cancellation. Do not expose publicly; production requires authentication, TLS, monitoring and a hardened server. Unexpected request-processing exceptions return a generic 500 without exposing exception details. Tests include malformed and truncated bodies, invalid numeric values, concurrent clients, a slow header sender, worker saturation, nonlocal Host rejection and generic internal-error handling.

## Offline trained digits classifier (separate from HTTP demo)

The toy model operates only on its bundled, normalized dataset and has no network service. The benchmark HTTP endpoint still uses synthetic fixed weights. This table provides a limited mapping to [MITRE ATLAS](https://github.com/mitre-atlas/atlas-data/blob/main/dist/ATLAS.yaml); it is not a complete ATLAS assessment.

| Threat / ATLAS | Current control | Evidence | Residual risk |
|---|---|---|---|
| Evasion (AML.T0043, craft adversarial data) | Measure bounded untargeted white-box robustness; no defense claim | Norm/range, epsilon-zero and finite-difference tests; measured curves | Other norms, defenses and stronger attacks are untested |
| Model extraction (AML.T0024.002) | Trained model is offline, no trained-model query endpoint | HTTP demo test suite uses synthetic inference only | Public weights/source are intentionally accessible; no extraction resistance claim |
| Training data poisoning (AML.T0020) | Hash-locked bundled dataset dependency; fixed stratified split | Training/split test | A trusted upstream package can still contain flawed or poisoned data; no poisoning experiment |
| Model supply chain (AML.T0010.003) | Array-only NPZ, trusted SHA-256 digest, schema/finite checks; no pickle loading | Tampered and malformed artifact rejection tests | A matching hash from an untrusted source is not authentication; trusted hashes must be distributed separately |
