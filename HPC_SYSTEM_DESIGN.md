# SprintVision HPC — Integrated HPC System Design

## Project title

**Design and Performance Evaluation of a Single-Node CPU-Based HPC System for AI-Assisted Sprint Video Analysis**

## Design objective

Design, implement and evaluate a reproducible single-node CPU-parallel system that distributes AI human-pose inference over sprint-video frames. The athlete-facing features (skeleton video, portrait conversion and figure-4 visual review) demonstrate the application context. The HPC contribution is the workload-driven architecture, process-level data parallelism, controlled benchmarking, resource profiling and operation of the deployed service.

The project does **not** claim to be a distributed supercomputer, nor does the pose model provide validated sprint-biomechanics measurements.

---

## Step 1 — Characterize the workload

### Workload

The input is a user-uploaded sprint video. OpenCV decodes the clip and extracts a bounded set of sampled image frames. A pretrained YOLO26n-Pose model estimates 17 two-dimensional body keypoints for detected people in each frame.

### Workload characteristics

| Characteristic | SprintVision workload |
|---|---|
| Computational intensity | Repeated neural-network inference per frame; expected to be compute-intensive, to be confirmed by profiling |
| Parallelism | Data parallel: frames can be inferred independently |
| Memory footprint | Model and inference buffers per process; worker memory can grow with process count |
| Data access | Sequential video decode, JPEG frame storage, independent frame reads, result aggregation |
| Communication | Low between workers; each returns keypoints/frame statistics |
| Input/output volume | Source video, sampled JPEGs, JSON/CSV keypoints, annotated MP4 and portrait MP4 |
| Correctness | Same inputs/settings across runs; all sampled frames must return a frame-stat record |

### Measurements collected by the application

After a run, the dashboard records uploaded file size, source dimensions, frame rate, sampled-frame count and sampled JPEG volume. The benchmark runner samples cgroup memory during the benchmark sweep and reads CPU quota/usage accounting when exposed by the container runtime.

Important: actual computational intensity, per-worker memory and bottleneck percentages are empirical values. They must not be inferred from the model name or invented in the report.

---

## Step 2 — Translate workload into requirements

### Current deployment budget

The Docker Compose service is configured with:

- CPU quota: **8 CPU cores**
- Memory limit: **12 GiB**
- Process ID limit: **256**
- Shared memory: **1 GiB**
- Port: localhost-only `127.0.0.1:8510`

These are adjustable deployment limits selected as a bounded initial budget. They are not claims that the application requires exactly 8 cores or at least 12 GiB.

### Resource requirements and policy

| Resource | Requirement / policy | Rationale |
|---|---|---|
| CPU | Multicore CPU; benchmark 1, 2 and 4 processes first | Independent inference tasks can run concurrently |
| RAM | Measure cgroup current/peak use; choose workers with headroom | Every process loads a model copy |
| GPU | Not required for current CPU experiment | Keeps CPU process scaling isolated |
| Storage | Space for upload, sampled frames, cached weights, temporary frames and exports | Video pipeline creates intermediate files |
| Network | No worker-to-worker network; outbound internet for first model download if uncached | Single-node design |
| Correctness | Frame count must match input count for every worker count | Prevents an apparently fast but incomplete result |
| Reliability | Container health check, restart policy and persistent model volume | Supports repeatable operation |
| Performance target | Empirical: choose fastest correct worker count inside resource budget | Parallel scaling is not assumed to be linear |

Eight workers are an optional stress test, not the default recommendation. If the per-process model copies cause memory pressure, use fewer workers.

---

## Step 3 — Select the architecture

### Selected architecture: single-node shared-memory CPU parallelism

```text
                    Windows host / Docker Desktop
          ┌────────────────────────────────────────────┐
          │            Docker Compose service           │
          │                                            │
Video ────┼──> OpenCV decode + sampled JPEG frames      │
          │                    │                       │
          │                    v                       │
          │         ProcessPoolExecutor (spawn)         │
          │          /          |          \           │
          │       Worker 1   Worker 2    Worker N       │
          │        YOLO        YOLO       YOLO           │
          │       CPU model   CPU model  CPU model      │
          │          \          |          /           │
          │           keypoints + frame statistics      │
          │                    │                       │
          │                    v                       │
          │        Streamlit / Plotly / CSV / MP4        │
          └────────────────────────────────────────────┘
                       │
              Persistent model volume
```

### Why not a distributed cluster?

The current workload is a course-scale single-video analysis. Frames are independent and require little communication, so one multicore node is a proportionate first architecture. A distributed cluster would add orchestration and data-transfer complexity before the workload demonstrates a need for multiple nodes.

### Why not a GPU in the first experiment?

The first experiment isolates CPU process-level parallelism. CPU and GPU results should be separate experiments because they use different execution hardware and resource bottlenecks. A later CPU-vs-GPU comparison is a valid extension once the CPU baseline is established.

---

## Step 4 — Choose the programming model and software environment

| Layer | Choice |
|---|---|
| Language | Python 3.11 |
| Process parallelism | `concurrent.futures.ProcessPoolExecutor` with `spawn` |
| AI inference | Ultralytics YOLO26n-Pose |
| Tensor runtime | PyTorch CPU-only wheels |
| Thread policy | One PyTorch intra-op thread per worker |
| Video/data | OpenCV, pandas |
| Interface/charts | Streamlit, Plotly |
| Deployment | Dockerfile + Docker Compose |

Each worker initializes its own model instance. The process pool distributes balanced chunks of image paths. One PyTorch intra-op thread per process reduces CPU oversubscription and makes the worker-count comparison easier to interpret.

---

## Step 5 — Benchmark and profile

### Experimental design

- Independent variable: worker-process count (1, 2, 4; optional 8).
- Baseline: 1 worker.
- Controls: same video, sampled frames, model checkpoint, image size, confidence threshold and repeat count.
- Repetitions: three by default; report median, minimum and maximum.

### Metrics

| Metric | Formula |
|---|---|
| Median inference time | Median of repeated timed runs |
| Throughput | Number of sampled frames / median inference seconds |
| Speedup | 1-worker median time / N-worker median time |
| Parallel efficiency | Speedup / effective worker count × 100% |
| Memory profile | Maximum sampled cgroup memory during the benchmark sweep |
| CPU profile | cgroup CPU usage relative to configured CPU quota, when available |

### Timing boundaries

**Included:** task dispatch, AI inference and result collection.

**Excluded:** video decoding/frame extraction, model download/loading, worker warm-up inference and preview rendering. Startup/warm-up time is reported separately.

### Correctness check

For every worker configuration, the engine checks that the number of processed frame outputs and frame-stat records equals the number of input frames. If this check fails, the benchmark stops rather than reporting a misleading time.

### Results policy

The project package contains no fabricated speedup, throughput, CPU percentage or memory result. The numbers must be collected on the actual Windows/Docker machine using the same uploaded clip and settings. Download the benchmark CSV and six-step Markdown report after the run.

---

## Step 6 — Operate and improve

### Operational controls

- Health check: Streamlit `/_stcore/health` endpoint.
- Restart policy: `unless-stopped`.
- Persistent model cache: named volume `sprintvision-hpc-models`.
- Resource caps: 8 CPU cores, 12 GiB RAM and 256 PIDs.
- Local-only service binding: `127.0.0.1:8510`.

### Commands

```powershell
# Build and start
cd E:\sprintvision_hpc
docker compose up -d --build

# Check service state
docker compose ps

# Monitor live CPU and RAM
docker stats sprintvision-hpc

# Follow application logs
docker compose logs -f sprintvision

# Stop while preserving the model-cache volume
docker compose down
```

Do not use `docker compose down -v` unless the model cache is intentionally being deleted.

### Improvement loop

After a meaningful change, repeat the same experiment with fixed input/settings, check correctness, compare runtime/resource measurements, and update the system design if the evidence justifies it.

---

## Application features and their role

| Feature | Role in the project |
|---|---|
| Pose estimation | AI workload under study |
| Sequential vs multi-process benchmark | Core HPC experiment |
| Skeleton MP4 export | Demonstrates end-user output from pose inference |
| Portrait converter | Application utility; not the HPC performance claim |
| Figure-4 review | Athlete-led visual review of 2D keypoint cues; not a validated biomechanics result |
| System-design/operations dashboard | Maps implementation to six-step integrated HPC course outcome |

## Limitations

1. YOLO pose output consists of approximate 2D COCO keypoints; it is not validated for sprint-biomechanics measurement.
2. The COCO-17 model does not include toe/forefoot landmarks. Automatic contact events are ankle/ground-line proxies, not verified forefoot touchdowns.
3. Pixel coordinates are not physical distances. Metric measurements require calibration and suitable camera geometry.
4. One machine and one workload do not establish general performance across hardware or datasets.
5. CPU performance may be affected by memory bandwidth, worker initialization, CPU scheduling, video resolution, Docker Desktop resource allocation and other running applications.
6. Actual Docker build, full YOLO inference and performance telemetry must be verified on the target PC.
