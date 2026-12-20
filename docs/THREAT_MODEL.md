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
