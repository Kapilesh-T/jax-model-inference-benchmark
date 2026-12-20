# Security

Synthetic data only. The local HTTP demo binds to loopback, limits request bodies to 4096 bytes, validates request framing, JSON content type and numeric inputs, accepts local Host headers only and limits concurrent workers to four. A five-second socket inactivity timeout and connection-wide socket shutdown deadline bound socket I/O but cannot cancel native JAX compute.

This is not a production server: no authentication, TLS, application-level rate limit or guarantee against denial of service. Never expose it publicly. See [the threat model](docs/THREAT_MODEL.md) for residual risks and controls.

Do not commit secrets or private datasets. Use private vulnerability reporting if enabled; otherwise report non-sensitive issues without exploit details.
