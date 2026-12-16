# Security

Synthetic data only. The HTTP demo binds to loopback, limits body size and validates numeric input. It is not production-ready: no authentication, TLS, concurrency controls or request timeouts. Never expose it publicly. Do not commit secrets or private datasets. Use private vulnerability reporting if enabled; otherwise report non-sensitive issues without exploit details.
