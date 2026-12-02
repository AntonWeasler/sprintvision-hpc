# SprintVision HPC

A local Streamlit prototype for **AI-assisted sprint-video pose extraction** and a **CPU process-parallelism benchmark**.

## What it does

1. Upload a sprint video (`.mp4`, `.mov`, `.avi`, `.mkv`, or `.m4v`).
2. Extract a bounded sample of video frames.
3. Run a pretrained Ultralytics YOLO26n-Pose model to estimate 2D human body keypoints.
4. Compare CPU inference using 1, 2, 4, or 8 worker processes.
5. Show annotated frame overlays, keypoint coordinates, execution time, throughput, speedup, and parallel efficiency.
6. Generate a separate frame-by-frame skeleton video: every frame in the selected clip segment is pose-estimated, annotated, and reassembled into a downloadable MP4.
7. Convert the original or skeleton-overlay clip to 9:16 portrait video using a full-frame blurred background or crop-to-fill layout. Original audio is preserved when present.
8. Review possible foot-contact events and the opposite leg's figure-4/power-position cues; add manual touchdown timestamps when you identify forefoot contacts more accurately by eye.
9. Compare left/right event summaries, inspect contact snapshots, and export the figure-4 review as CSV.
10. Export keypoint coordinates and benchmark results as CSV files.

**The first implementation deliberately uses CPU-only inference.** The benchmark is about CPU process-level parallelism. It does not use the NVIDIA GPU.

## Recommended setup: Docker Desktop (Windows)

Docker Compose runs the website and benchmark runner in one Linux container. The benchmark runner starts its worker processes inside that container. This avoids a separate Windows Python installation and keeps the Python/package environment isolated from your other projects. The image installs pinned CPU-only PyTorch 2.10.0 / Torchvision 0.25.0 because this experiment deliberately measures CPU parallelism; it does not need CUDA libraries. PyTorch publishes a separate CPU wheel index for this purpose.

### Start

1. Start Docker Desktop and wait until the engine is running.
2. Open PowerShell in this project folder.
3. Run:

   ```powershell
   docker compose up -d --build
   ```

4. Open **http://localhost:8510**.
5. Upload a sprint video.
6. Click **Generate skeletal structure video** to export every frame with a 2D skeleton overlay, or click **Run pose extraction + HPC benchmark** to compare worker counts on the sampled-frame workload.

The first build installs Python dependencies. The first benchmark downloads the `yolo26n-pose.pt` model checkpoint. Both are one-time setup costs unless you rebuild/remove the relevant image or model volume.

The Compose service is named `sprintvision`; its container is `sprintvision-hpc`. The host port is **8510** and the container port is **8501**, avoiding the common 8501 host-port collision. The service binds to `127.0.0.1`, so it is local to this PC by default.

### Useful Docker commands

```powershell
# Follow app logs
docker compose logs -f sprintvision

# Check container status and health
docker compose ps

# Restart the app
docker compose restart sprintvision

# Rebuild after changing Python source or dependencies
docker compose up -d --build

# Stop/remove the container (keeps the model-cache volume)
docker compose down

# Stop/remove the container AND delete the cached model volume
# WARNING: the next run will download model weights again
docker compose down -v
```

The named volume `sprintvision-hpc-models` stores downloaded model weights and Ultralytics configuration across container recreations. Uploaded videos and sampled frames are processed in a temporary directory and are not retained after a run.

### Resource note

Each worker process loads its own model copy. Start with 1, 2, and 4 workers. Eight workers can consume substantially more RAM. Docker Desktop's CPU and memory allocation also bounds the resources available to the container; record those settings when reporting benchmark results.

## Optional: run natively on Windows

Docker is the recommended path. The native launcher remains available if needed:

1. Install Python 3.11 or newer.
2. Run `run_windows.bat` from PowerShell or Command Prompt.
3. Open the local URL printed in the terminal (normally `http://localhost:8501`).

## Frame-by-frame skeleton video export

The app also offers a separate video-export workflow. It decodes consecutive frames from the uploaded clip, distributes them across the selected CPU worker processes, runs YOLO26n-Pose on every frame, draws keypoints and skeleton connections (without bounding boxes or class labels), and writes the annotated frames back in their original order into an MP4. The export preserves the source frame rate and resolution reported by OpenCV (padding by at most one pixel when an even video dimension is required). It uses H.264 encoding through FFmpeg for browser-friendly playback when available, with an OpenCV MP4V fallback. The first version does not preserve audio.

The sidebar lets the user render the first 15 seconds, the first 30 seconds, or the entire clip, and choose 1, 2, or 4 CPU workers. Each process loads its own model copy. The generated MP4 is available for in-browser preview and download. This export is a separate feature and its elapsed time is **not** included in the formal worker-count benchmark metrics.

The benchmark and the export have different workloads by design: the benchmark samples frames according to the frame-stride and maximum-frame settings, while the skeleton-video export processes every consecutive frame in the selected segment to keep the output motion continuous.


## Portrait video converter

The Portrait converter exports a 9:16 MP4 in either of two layouts:

- **Blurred background + full frame** (recommended for sprint clips): retains the full original image in the centre and fills the remaining portrait canvas with a blurred, cropped copy of the same frame.
- **Crop to fill**: makes the image fill the portrait canvas and lets the user set the horizontal crop anchor from left to right. This can crop off a runner moving across a landscape frame, so preview carefully.

Output sizes are 720×1280 and 1080×1920. FFmpeg encodes H.264 and carries the original audio stream when present. The skeleton-overlay export itself is silent in this version, so converting that output will remain silent.

## Figure-4 power-position review

The form checker uses the same per-frame YOLO pose landmarks saved during skeleton-video generation; it does not run a second inference pass. For each possible stance-foot contact it evaluates the **opposite swing leg** using three configurable 2D cues:

1. Swing-knee flexion falls inside the athlete's selected target range (default 55–135°; editable, not a universal standard).
2. Swing knee is ahead of the same-side hip in the selected running direction.
3. Swing ankle is behind the swing knee (a compact/folded lower-leg cue).

The tool reports 0–3 matching cues for each candidate. It also provides left/right summaries, a time-versus-knee-flexion chart, frame snapshots, and a CSV report. The user can keep or discard auto-generated contact candidates and enter manual left/right touchdown times in seconds when they can identify actual forefoot landings more accurately.

**Contact-detection limitation:** the COCO-17 pose format contains ankle centres but no toe, forefoot, heel, or plantar-surface landmarks. Automatic events are therefore *ankle/ground-line contact candidates* based on a manually calibrated track line and low vertical ankle movement. They are not confirmed forefoot contacts. A fixed side-on camera, visible track surface, good lighting, and high frame rate improve review quality. Use manual touchdown markers for the exact contact frames you want scored.

**Figure-4 interpretation limitation:** the model provides 2D joint centres, not a validated sprint-mechanics measurement. The three checks are user-configurable visual cues designed for athlete/coach review; they do not diagnose injury or establish an objectively optimal technique. The cue thresholds should be adjusted with your coach and checked against the actual video.

## Benchmark method

### Independent variable

Number of worker processes: 1, 2, 4, and/or 8.

### Dependent variables

- **Inference time:** median wall-clock time across the selected repeated runs.
- **Throughput:** sampled frames divided by median inference time.
- **Speedup:** 1-worker median inference time divided by the N-worker median inference time.
- **Parallel efficiency:** speedup divided by the effective worker count, multiplied by 100%.

### Controls

The model, uploaded video, sampled frame set, confidence threshold, input image size, and repeat count are held constant across worker counts. Each child process loads its own model instance and is restricted to one PyTorch intra-op thread. The 1-worker result is the sequential baseline.

### Timing boundaries

Included in the reported inference time:

- Dispatching frame chunks to processes
- AI pose inference
- Returning and collecting numerical keypoint results

Excluded from the reported inference time:

- Video decoding and frame extraction
- Model download and model loading in each process
- Worker warm-up inference(s) used to ensure every child process is initialized
- Rendering the small annotated preview images

Startup plus warm-up time is shown separately. This makes the main comparison a steady-state inference benchmark rather than a model-startup benchmark.

## Important interpretation limits

- The model estimates 17 2D COCO body keypoints (for example shoulders, hips, knees, and ankles). It does **not** directly measure sprint speed, ground-contact time, ground reaction force, or validated joint angles.
- Pixel coordinates are not distances in metres. Physical measurement requires camera calibration, a known scale, and appropriate camera placement.
- The keypoint model was pretrained on a general human-pose dataset, not specifically validated as a sprint-biomechanics measurement instrument.
- The benchmark measures one computer and one workload. Results may differ with video resolution, worker count, operating-system scheduling, thermal conditions, Docker Desktop resource allocation, and other active applications.
- More processes do not guarantee a faster run. Model duplication, memory bandwidth, CPU scheduling, and process communication can reduce scaling efficiency.
- For a fair benchmark, keep the same video and sidebar settings when comparing worker counts. Close other heavy applications and repeat the experiment.

## Files

- `app.py` — Streamlit website and dashboard
- `engine.py` — frame extraction, worker initialization, inference, and benchmarking
- `hpc_system.py` — runtime resource telemetry and six-step design report generation
- `HPC_SYSTEM_DESIGN.md` — full six-step workload-to-operation design
- `PRESENTATION_NOTES.md` — 6-minute presentation script and lecturer Q&A
- `DEMO_CHECKLIST.md` — presentation-day run and fallback checklist
- `SprintVision_HPC_Integrated_Design.pptx` — 9-slide course-outcome presentation deck
- `benchmark_runner.py` — standalone benchmark process that owns the benchmark process pool
- `video_runner.py` — standalone frame-by-frame skeleton-video export process
- `form_analysis.py` — possible-contact detection and figure-4 cue review
- `portrait_converter.py` — 9:16 portrait conversion using FFmpeg
- `requirements.txt` — Python dependencies
- `Dockerfile` and `compose.yaml` — container build and runtime configuration
- `run_docker_windows.bat` — optional Windows Docker launcher
- `run_windows.bat` — optional native Windows launcher
- `PROPOSAL_NOTES.md` — draft research framing and methodology

## Licensing note

Ultralytics is distributed under AGPL-3.0 by default. Check the applicable Ultralytics license terms before redistributing or deploying a modified application, especially outside a classroom or non-commercial research context. The pretrained model checkpoint is downloaded from the Ultralytics distribution on first use.

## Local checks

Run the pure-Python form-analysis tests with:

```powershell
python -m unittest discover -s tests -v
```

The test suite covers contact-candidate scoring and manually marked touchdown frames. It does not test full YOLO inference or Docker image builds.

## Integrated HPC system design (six-step course outcome)

SprintVision is intentionally designed as a **single-node CPU-parallel system**. It is not presented as a distributed cluster. The current frame-level workload has independent inference tasks, low worker-to-worker communication, and a practical course-scale input size. A shared-memory multicore host is therefore the simplest architecture to test first.

### 1. Characterize the workload

- Compute: repeated YOLO human-pose inference over sampled sprint-video frames.
- Parallelism: data parallel; frame chunks are independent and distributed to separate Python worker processes.
- Memory: every worker initializes its own model instance. Memory use can increase with worker count, so it must be measured.
- Data access: sequential video decoding, sampled JPEG files, independent frame reads, result aggregation and export writes.
- Communication: low between workers; each returns frame statistics and keypoint coordinates.
- I/O: uploaded video, sampled frames, model-weight cache, annotated MP4 and CSV outputs.

The app reports uploaded-file size, source frame size/rate, sampled frame count and sampled JPEG volume after a benchmark run. Workload intensity and memory footprint are measured at runtime where possible; they are not guessed from the model name.

### 2. Translate workload into requirements

The default Docker resource budget is **8 CPU cores, 12 GiB memory and 256 process IDs**. These are deployment limits, not claims about minimum requirements. They can be changed in `compose.yaml`. Start the experiment with 1, 2 and 4 workers; use 8 only as a stress test if memory headroom remains. Each worker holds a separate pose model instance.

- CPU: multicore host; compare worker-process counts under a fixed CPU quota.
- RAM: monitor cgroup current/peak use; choose worker count based on observed memory headroom.
- GPU: not needed for the CPU-only comparison; GPU acceleration belongs in a separate controlled experiment.
- Storage: source upload, JPEG samples, cached model weights, temporary annotation frames, exported MP4 and CSV files.
- Network: no worker-to-worker networking; internet is needed for the initial model download if weights are not cached.
- Correctness/reliability: require each worker configuration to return exactly the input frame count; keep input settings constant and use Docker health checks and a persistent model volume.
- Performance target: empirical. Report the fastest worker count that satisfies correctness and stays within the resource budget. Do not promise linear speedup.

### 3. Select the architecture

**Selected:** one shared-memory Docker node using process-level CPU parallelism. This matches the independent frame workload and keeps deployment, debugging and resource control manageable. A distributed cluster is not justified for the current workload size because cluster scheduling and data movement would add complexity without a demonstrated need. GPU/hybrid execution is a future comparison after the CPU baseline is established.

### 4. Choose the programming model and software environment

- Python `ProcessPoolExecutor`, `spawn` start method; one model copy per process.
- Ultralytics YOLO26n-Pose for 2D human keypoints; PyTorch CPU inference.
- One PyTorch intra-op thread per worker to limit oversubscription.
- OpenCV for frame decode/encode; Streamlit and Plotly for interface and charts.
- Docker Compose, Python 3.11, CPU-only PyTorch wheels.

### 5. Benchmark and profile

The benchmark uses a 1-worker sequential baseline, then 2- and 4-worker comparisons (optional 8-worker stress test). The input frames, model, resolution, confidence threshold and number of repeats are held constant.

- Inference time: median wall-clock time of repeated runs.
- Throughput: processed sampled frames / median inference seconds.
- Speedup: 1-worker median / N-worker median.
- Parallel efficiency: speedup / effective worker count × 100%.
- Timed: chunk dispatch, AI inference and result collection.
- Excluded: video decode/frame extraction, model download/loading, worker warm-up and preview drawing.
- Correctness: each worker configuration must return one frame-stat record per input frame; a failed frame-count check stops the benchmark.
- Resource profiling: the benchmark runner samples cgroup memory throughout the sweep and records CPU quota/current/peak memory metadata. CPU percentage is shown when cgroup CPU accounting is exposed. Docker Desktop / `docker stats` remains the operational live monitor.

**Do not fill the results table with invented numbers.** Run the same clip on the target machine and use the returned CSV/JSON report as the experimental evidence.

### 6. Operate and improve

- Docker health check monitors Streamlit's health endpoint.
- `restart: unless-stopped` restarts the application after an unexpected stop.
- Named volume `sprintvision-hpc-models` preserves model weights across rebuilds.
- Port binding is localhost-only (`127.0.0.1:8510`).
- Container limits: 8 CPU, 12 GiB RAM, 256 PIDs. Adjust in Compose to fit Docker Desktop's global allocation.
- Live monitoring: `docker stats sprintvision-hpc`.
- Logs: `docker compose logs -f sprintvision`.
- Stop without deleting cached weights: `docker compose down`. Avoid `docker compose down -v` unless you intentionally want to delete the model cache.
- Improvement loop: change one variable at a time, preserve run settings/input, repeat the benchmark and compare measured results.

### Current evidence boundary

The code and local pure-Python tests can be checked in the development environment. Full YOLO inference, Docker image build, actual CPU scaling and cgroup telemetry must be verified on the target Windows/Docker machine before claiming they passed. The pose model provides approximate 2D keypoints and is not a validated sprint-biomechanics instrument.
