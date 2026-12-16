# Reproducing experiments

Use Python 3.12 and the CPU benchmark artifact from the selected successful CI run. It includes raw JSON, CSV and environment-lock.txt (pip freeze). Install the exported versions in a clean matching Linux environment and repeat the workload. This is a platform-specific environment snapshot, not a hash-verified cross-platform lock. Record CPU model, thread settings and variability across fresh processes. External GPU evidence is not an independent measurement.
