# SprintVision HPC — Proposal Notes

## Proposed title

**Performance Evaluation of CPU-Based Parallel Processing for AI Human Pose Estimation in Sprint Videos**

Alternative shorter title: **SprintVision HPC: Parallel AI Pose Estimation for Sprint Video Analysis**

## Background

Sprint video can be inspected frame by frame to observe an athlete's posture and limb positions. Manually extracting body landmarks from many frames is time-consuming. Human pose-estimation models can automate the extraction of approximate 2D body keypoints. However, processing video frame-by-frame can become computationally expensive as video duration and frame count increase.

Because each sampled frame can be processed independently by a pose-estimation model, the workload is suitable for data parallelism. This project applies process-level parallel computing to distribute sprint-video frames across CPU workers, then measures how worker count affects inference performance.

## Problem formulation

How does increasing the number of CPU worker processes affect the execution time, throughput, speedup, and parallel efficiency of AI-based human pose estimation on sprint-video frames?

## Objectives

1. Develop a web-based prototype that accepts sprint video and extracts 2D body keypoints using a pretrained AI pose-estimation model.
2. Implement a sequential one-worker baseline and multi-process CPU inference for the same sampled frames.
3. Measure and compare execution time, throughput, speedup, and parallel efficiency for different worker counts.
4. Present annotated frame outputs and numerical keypoint data for athlete-led visual inspection.
5. Provide a separate export that applies the pose skeleton to every frame in a selected sprint-video segment and reassembles those annotated frames into a video.

## System design

- **Input:** Sprint video file.
- **Preprocessing:** Sequential video decode and frame sampling.
- **AI:** Pretrained YOLO26n-Pose model estimates COCO body keypoints.
- **Parallel computation:** Divide the same sampled frame list into balanced contiguous chunks and distribute chunks to independent CPU processes. Each process loads its own model and uses one PyTorch intra-op thread.
- **Output:** Pose overlays, per-frame detection counts, keypoint coordinate CSV, benchmark charts, a downloadable frame-by-frame annotated MP4, 9:16 portrait exports, and contact-by-contact figure-4 review CSV/snapshots. The video export processes every frame in the selected segment; the formal benchmark still uses the configured sampled-frame set.
- **Interface:** Local Streamlit website.

## Research variables

| Type | Variable | Description |
|---|---|---|
| Independent | Worker count | 1, 2, 4, and/or 8 processes |
| Dependent | Inference time | Median time for timed inference runs |
| Dependent | Throughput | Frames processed per second |
| Dependent | Speedup | Sequential baseline time / parallel time |
| Dependent | Parallel efficiency | Speedup / worker count × 100% |
| Controlled | Model | Same YOLO26n-Pose checkpoint |
| Controlled | Input | Same uploaded video and sampled frame list |
| Controlled | Image size | Same inference resolution |
| Controlled | Confidence threshold | Same detection threshold |
| Controlled | Runtime threads | One PyTorch intra-op thread per process |
| Controlled | Repeats | Same number of measured runs per worker count |

## Hypothesis

Increasing the number of worker processes is expected to reduce inference time initially because independent frames can be processed concurrently. Speedup is not expected to increase perfectly linearly. At higher worker counts, process overhead, memory bandwidth, CPU scheduling, and resource contention may reduce parallel efficiency or cause performance to plateau.

## Scope and limitations

This project evaluates the computational performance of AI pose inference, not the athletic performance of the runner. The AI returns approximate 2D keypoints; the project does not claim to automatically measure sprint velocity, ground-contact time, force, or validated joint angles. Any biomechanical interpretation is performed by the athlete and treated as qualitative unless a calibrated measurement method is added.

The current implementation uses CPU-only inference to isolate process-level parallelism. A future extension could compare CPU multiprocessing with GPU inference, but those results should be reported as a separate experiment rather than mixed into the CPU worker-count benchmark.

## Planned demo flow

1. Open the local website.
2. Upload a sprint video.
3. Show sampled video frames and AI pose overlays.
4. Run 1-, 2-, and 4-worker CPU benchmarks (optionally 8 workers).
5. Explain execution-time, speedup, and efficiency charts.
6. Preview and download the separate frame-by-frame skeleton MP4.
7. Inspect possible contact events and the opposite leg's figure-4 cue at touchdown; add manual left/right touchdown times where needed.
8. Compare left/right summaries and download the contact review CSV.
9. Convert the original or skeleton clip to portrait 9:16.
10. Download keypoint and benchmark CSV files, then explain the measurement limits.


## Athlete-facing figure-4 review extension

The figure-4 review reuses frame-level pose coordinates from the skeleton-video inference. The athlete calibrates the visible track line, selects running direction, and sets a knee-flexion target range. A possible contact event is flagged when an ankle keypoint is near the calibrated ground-line band and shows relatively low vertical movement. At the candidate frame, the opposite leg is reviewed for swing-knee flexion, forward knee position relative to the hip, and ankle position behind the knee. The athlete can manually supply left/right touchdown times to add exact contact frames that are missed by the ankle proxy.

The model's COCO-17 landmark set does not include toe/forefoot/heel points, so the automated detector cannot distinguish forefoot contact from heel/midfoot contact. The candidate events must be manually reviewed. The figure-4 criteria and angle range are coaching-cue settings for the athlete's review, not published normative cutoffs or a validated pass/fail score.

## Portrait export extension

The portrait converter can process either the original upload or the skeleton-overlay export. It supports a blurred-background layout that retains the complete landscape frame and a crop-to-fill layout with adjustable horizontal anchoring. It outputs 720×1280 or 1080×1920 H.264 MP4 and preserves source audio when present. A skeleton-overlay source remains silent because the current skeleton renderer does not mux source audio.

## References to verify and cite in the report

- Ultralytics, **Pose Estimation documentation**: https://docs.ultralytics.com/tasks/pose
- Ultralytics, **Predict Mode documentation**: https://docs.ultralytics.com/modes/predict
- Ultralytics, **Thread-Safe Inference guidance**: https://docs.ultralytics.com/guides/yolo-thread-safe-inference
- Python documentation, **`concurrent.futures` — ProcessPoolExecutor**: https://docs.python.org/3/library/concurrent.futures.html#processpoolexecutor
- Bramah et al. (2024), **The Sprint Mechanics Assessment Score: A Qualitative Screening Tool for the In-field Assessment of Sprint Running Mechanics**, *American Journal of Sports Medicine*. https://doi.org/10.1177/03635465241235525
- Clark et al. (2025), **Angular kinematics during top speed sprinting in male intercollegiate track and field and team sport athletes**, *Frontiers in Sports and Active Living*. https://doi.org/10.3389/fspor.2025.1535798

## Integrated HPC course-outcome mapping

The final system follows six steps: **(1) characterize workload, (2) translate workload into requirements, (3) select architecture, (4) choose programming model/software, (5) benchmark/profile, and (6) operate/improve**. See `HPC_SYSTEM_DESIGN.md` for the full requirements-to-operation rationale, including CPU/RAM limits, architecture selection, timing boundaries, correctness checks and operational commands.

The selected architecture is a single-node, shared-memory CPU system. Frames are independent data-parallel tasks distributed using Python `ProcessPoolExecutor` with the `spawn` context. Each process owns one YOLO model instance and uses one PyTorch intra-op thread. A distributed cluster is not selected because the current frame workload is course-scale and has low inter-worker communication; GPU/hybrid execution is reserved for a separate future comparison.

The Docker service is configured with an 8-core CPU quota, 12 GiB RAM limit and 256 PID limit; these are adjustable deployment budgets, not measured minimum requirements. Benchmark telemetry samples cgroup memory and CPU accounting when exposed by the Docker runtime. Actual performance values remain to be collected on the target machine.
