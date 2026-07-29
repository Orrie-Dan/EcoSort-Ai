# EcoSort AI — Locust flood-request results

Load profile for all runs below: **10 concurrent users**, spawn rate **2/s**,
mostly `POST /predict` (real waste JPEG uploads) with light `GET /health`.

Artifacts live next to this file (`*_stats.csv`, `*_stats_history.csv`, `*.html`).

## Summary table

| Setup | /predict reqs | Failures | Median (ms) | Avg (ms) | p95 (ms) | Req/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local API (1 uvicorn process) | 281 | **0** | 430 | 720 | 2100 | 6.43 |
| Docker — **1** API container | 116 | **0** | 2300 | 2352 | 3700 | 2.70 |
| Docker — **2** API containers | 76 | **0** | 3300 | 4486 | 13000 | 1.62 |
| Docker — **3** API containers | 55 | **0** | 6100 | 6356 | 13000 | 1.25 |

All Docker runs were fronted by Nginx (`docker compose` + `--scale api=N`).

## Interpretation

- **Correctness:** Under flood traffic the model stayed healthy — **0 prediction failures** in every successful Locust run once the weights-fallback loader was in place.
- **Latency vs containers:** On this laptop Docker Desktop had ~**3.6 GiB** RAM. Each TensorFlow API replica needs hundreds of MB–1+ GB. Scaling to 2–3 replicas without more RAM/CPU **increased** median and p95 latency and **reduced** throughput because workers contended for the same host resources (CPU thrashing / memory pressure).
- **Takeaway for production:** Horizontal scale helps only when each replica has enough CPU/RAM (or GPU). Otherwise prefer **1 well-resourced replica** (or vertical scale) until the host can support more.

## How to reproduce

```powershell
# From ecosort-ai/
# 1 container
docker compose up --build -d --scale api=1
powershell -File locust/run_locust.ps1 -Users 10 -RunTime 45s -CsvName locust_docker_1container

# 2 containers
docker compose up -d --scale api=2
powershell -File locust/run_locust.ps1 -Users 10 -RunTime 45s -CsvName locust_docker_2container

# 3 containers
docker compose up -d --scale api=3
powershell -File locust/run_locust.ps1 -Users 10 -RunTime 45s -CsvName locust_docker_3container
```

Notes:

- Run Locust from a directory other than the project root (the helper script uses `%TEMP%`) so the local `locust/` folder does not shadow the installed Locust package.
- Ensure `models/v1.3.weights.h5` exists (generated from the trained `.keras` file) so Docker can load the model even when Keras versions differ.

## Smoke checks performed

- `GET /health` → `model_loaded: true`, version `v1.3`
- `POST /predict` with sample waste images → class + confidence returned
- Locust HTML reports: `locust_docker_*container.html`
