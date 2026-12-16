# Security

Synthetic data only. The HTTP demo binds to loopback, limits body size and validates numeric input and JSON content type, and sets a five-second socket inactivity timeout. It is not production-ready: no authentication, TLS, or concurrency controls. Never expose it publicly. Do not commit secrets or private datasets. Use private vulnerability reporting if enabled; otherwise report non-sensitive issues without exploit details.
