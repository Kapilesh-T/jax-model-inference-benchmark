# Local inference threat model

Scope: synthetic model, loopback HTTP, single process. Assets: availability, input integrity and local environment. Trust boundary: HTTP request parser and JSON input.

| Threat | Control | Residual risk |
|---|---|---|
| Oversized payload | 4096-byte limit | Slow clients can occupy the single worker |
| Invalid numeric input | Shape, type, magnitude and finite checks | No semantic model validation |
| Network exposure | Loopback binding | Local processes can access endpoint |
| Dependency compromise | Mandatory pip-audit | Unknown vulnerabilities remain |
| Resource exhaustion | Socket inactivity timeout and fixed input shape | No absolute request deadline or rate limiting |

Do not expose publicly. Production deployment requires authentication, TLS, concurrency limits, absolute deadlines, monitoring and a hardened server. Tests cover valid requests, malformed JSON, oversized bodies, unsupported media types and unknown routes.
