# SprintVision HPC — presentation-day checklist

## Before presenting

1. Start Docker Desktop and wait until the engine is running.
2. Open PowerShell in `E:\sprintvision_hpc`.
3. Run `docker compose up -d --build`.
4. Check `docker compose ps` until the service is healthy.
5. Open `http://localhost:8510`.
6. Upload a short sprint video (10–15 seconds is enough for the demo).
7. Use a small benchmark first if time is tight: frame stride 3, max sampled frames 60, image size 416 or 512, workers 1 and 2, repeats 1. If successful and time remains, repeat with 1, 2, 4 workers and 3 repeats for the formal comparison.
8. Scroll to **Integrated HPC system design** and show the six tabs.
9. Download the Markdown system design report and benchmark CSV if the run completes.

## What to show

- Workload: video → sampled frames → independent pose-inference tasks.
- Architecture: one Docker node → Python process pool → CPU worker processes → keypoint output.
- Benchmark: 1-worker baseline vs. 2/4 workers; read the actual output values only.
- Profile: container CPU quota and RAM limit; benchmark-sweep memory and CPU samples if the runtime exposes cgroup data.
- Operations: health check, persistent model cache, Docker logs and `docker stats`.

## If the model download or benchmark takes too long

Do not invent a result. Present the architecture, controls, benchmark metrics and correctness gate. State plainly that the end-to-end inference measurement is pending on the target machine. The code may be implemented while the experimental results are still outstanding.

## Commands

```powershell
docker compose ps
docker stats sprintvision-hpc
docker compose logs --tail 100 sprintvision
```
