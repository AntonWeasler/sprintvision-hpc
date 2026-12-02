"""CPU pose-inference workers and a small, reproducible benchmark harness."""
from __future__ import annotations

# Set common numerical-library thread limits before importing torch/ultralytics.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import multiprocessing as mp
import json
import re
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

DEFAULT_MODEL = "yolo26n-pose.pt"
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

_WORKER_MODEL = None
_WORKER_IMGSZ = 512
_WORKER_CONF = 0.25


def extract_video_frames(
    video_path: str | Path,
    output_dir: str | Path,
    frame_stride: int = 3,
    max_frames: int = 120,
) -> dict[str, Any]:
    """Decode a video sequentially and save a bounded sample of JPEG frames.

    Extraction is deliberately outside the timed inference region. The benchmark
    therefore measures AI inference plus process dispatch/result collection, not
    video decoding.
    """
    import cv2

    video_path = str(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("OpenCV could not open this video. Try an MP4 encoded with H.264.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 30.0
    reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frame_paths: list[str] = []
    frame_index = 0
    saved = 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % frame_stride == 0:
            frame_file = output_dir / f"frame_{frame_index:08d}.jpg"
            written = cv2.imwrite(
                str(frame_file), frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 92],
            )
            if written:
                frame_paths.append(str(frame_file))
                saved += 1
        frame_index += 1
    cap.release()

    if not frame_paths:
        raise ValueError("No frames were extracted from the uploaded video.")

    return {
        "frame_paths": frame_paths,
        "fps": fps,
        "reported_total_frames": reported_total,
        "decoded_until_frame": frame_index,
        "width": width,
        "height": height,
        "sampled_frames": len(frame_paths),
        "frame_stride": frame_stride,
    }


def ensure_model_cached(model_name: str = DEFAULT_MODEL) -> None:
    """Download/load the weights once in the parent before spawning workers."""
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch only allows this setting once per process.
        pass
    YOLO(model_name)


def _init_worker(model_name: str, imgsz: int, conf: float) -> None:
    """Initialize one independent YOLO model per child process."""
    global _WORKER_MODEL, _WORKER_IMGSZ, _WORKER_CONF

    import cv2
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    cv2.setNumThreads(0)

    _WORKER_IMGSZ = int(imgsz)
    _WORKER_CONF = float(conf)
    _WORKER_MODEL = YOLO(model_name)


def _frame_index_from_path(path: str) -> int:
    match = re.search(r"frame_(\d+)", Path(path).stem)
    return int(match.group(1)) if match else -1


def _warmup_worker(image_path: str) -> int:
    """Run one unmeasured inference so model/runtime warm-up is not timed."""
    global _WORKER_MODEL
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model was not initialized.")
    _WORKER_MODEL.predict(
        source=image_path,
        imgsz=_WORKER_IMGSZ,
        conf=_WORKER_CONF,
        device="cpu",
        verbose=False,
        save=False,
    )
    # Keep this worker occupied briefly so concurrently-starting workers can
    # finish initialization before warm-up jobs are drained by one fast process.
    time.sleep(0.12)
    return os.getpid()


def _process_chunk(image_paths: list[str]) -> dict[str, Any]:
    """Run pose estimation for one chunk and return compact numerical outputs."""
    global _WORKER_MODEL
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model was not initialized.")
    if not image_paths:
        return {"rows": [], "frame_stats": [], "previews": [], "frames": 0}

    results = _WORKER_MODEL.predict(
        source=image_paths,
        imgsz=_WORKER_IMGSZ,
        conf=_WORKER_CONF,
        device="cpu",
        batch=min(8, len(image_paths)),
        verbose=False,
        save=False,
    )

    rows: list[dict[str, Any]] = []
    frame_stats: list[dict[str, int]] = []
    previews: list[dict[str, Any]] = []

    for result_index, result in enumerate(results):
        image_path = image_paths[result_index]
        frame_index = _frame_index_from_path(image_path)
        keypoint_data = None
        if getattr(result, "keypoints", None) is not None:
            keypoint_data = result.keypoints.data

        if keypoint_data is not None:
            keypoints = keypoint_data.detach().cpu().numpy()
            detection_count = int(keypoints.shape[0])
            for person_index, person_points in enumerate(keypoints):
                for keypoint_index, point in enumerate(person_points):
                    x = float(point[0]) if len(point) > 0 else float("nan")
                    y = float(point[1]) if len(point) > 1 else float("nan")
                    confidence = float(point[2]) if len(point) > 2 else None
                    name = (
                        KEYPOINT_NAMES[keypoint_index]
                        if keypoint_index < len(KEYPOINT_NAMES)
                        else f"keypoint_{keypoint_index}"
                    )
                    rows.append({
                        "frame_index": frame_index,
                        "person_index": person_index,
                        "keypoint_index": keypoint_index,
                        "keypoint": name,
                        "x_px": x,
                        "y_px": y,
                        "confidence": confidence,
                    })
        else:
            detection_count = 0

        frame_stats.append({
            "frame_index": frame_index,
            "detections": detection_count,
        })

    return {
        "rows": rows,
        "frame_stats": frame_stats,
        "previews": previews,
        "frames": len(image_paths),
    }


def _render_preview(image_path: str) -> dict[str, Any]:
    """Create an annotated preview outside the timed benchmark region."""
    global _WORKER_MODEL
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model was not initialized.")
    import cv2

    results = _WORKER_MODEL.predict(
        source=image_path,
        imgsz=_WORKER_IMGSZ,
        conf=_WORKER_CONF,
        device="cpu",
        verbose=False,
        save=False,
    )
    plotted = results[0].plot()
    ok, encoded = cv2.imencode(".jpg", plotted)
    if not ok:
        raise RuntimeError("Could not encode the annotated preview frame.")
    return {
        "frame_index": _frame_index_from_path(image_path),
        "jpeg": encoded.tobytes(),
    }


def _balanced_chunks(items: list[str], parts: int) -> list[list[str]]:
    """Split into near-equal contiguous chunks, preserving original order."""
    chunks: list[list[str]] = []
    base, extra = divmod(len(items), parts)
    start = 0
    for index in range(parts):
        size = base + (1 if index < extra else 0)
        chunks.append(items[start:start + size])
        start += size
    return [chunk for chunk in chunks if chunk]


def _annotate_video_chunk(
    image_paths: list[str],
    output_dir: str,
    pose_dir: str,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Infer, draw skeletons, and persist one representative person's landmarks."""
    global _WORKER_MODEL
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model was not initialized.")

    import cv2

    destination = Path(output_dir)
    pose_destination = Path(pose_dir)
    destination.mkdir(parents=True, exist_ok=True)
    pose_destination.mkdir(parents=True, exist_ok=True)
    processed = 0
    frames_with_pose = 0
    pose_frames: list[dict[str, Any]] = []
    batch_size = max(1, int(batch_size))

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start:start + batch_size]
        results = _WORKER_MODEL.predict(
            source=batch_paths,
            imgsz=_WORKER_IMGSZ,
            conf=_WORKER_CONF,
            device="cpu",
            batch=min(batch_size, len(batch_paths)),
            verbose=False,
            save=False,
        )
        if len(results) != len(batch_paths):
            raise RuntimeError(
                "Pose model returned a different number of results than input frames."
            )

        for image_path, result in zip(batch_paths, results):
            keypoints = getattr(result, "keypoints", None)
            frame_index = _frame_index_from_path(image_path)
            chosen_points: list[list[float]] = []
            if keypoints is not None and getattr(keypoints, "data", None) is not None:
                points_array = keypoints.data.detach().cpu().numpy()
                if len(points_array) > 0:
                    frames_with_pose += 1
                    # For multi-person clips, follow the largest detected person
                    # in each frame. This is a practical default, not identity tracking.
                    selected_index = 0
                    boxes = getattr(result, "boxes", None)
                    if boxes is not None and getattr(boxes, "xyxy", None) is not None:
                        xyxy = boxes.xyxy.detach().cpu().numpy()
                        if len(xyxy) == len(points_array):
                            areas = [
                                max(0.0, float(box[2] - box[0])) *
                                max(0.0, float(box[3] - box[1]))
                                for box in xyxy
                            ]
                            selected_index = int(max(range(len(areas)), key=areas.__getitem__))
                    chosen_points = [
                        [float(value) for value in point[:3]]
                        for point in points_array[selected_index]
                    ]
            pose_frames.append({"frame_index": frame_index, "keypoints": chosen_points})

            # Draw skeleton/keypoints only; omit boxes and class labels.
            annotated = result.plot(
                boxes=False, labels=False, conf=False, kpt_line=True,
                kpt_radius=4, line_width=2,
            )
            output_path = destination / f"annotated_{frame_index:08d}.jpg"
            written = cv2.imwrite(
                str(output_path), annotated,
                [int(cv2.IMWRITE_JPEG_QUALITY), 94],
            )
            if not written:
                raise RuntimeError(f"Could not write annotated frame {frame_index}.")
            processed += 1

    pose_file = pose_destination / f"pose_chunk_{os.getpid()}.json"
    pose_file.write_text(json.dumps(pose_frames, separators=(",", ":")), encoding="utf-8")
    return {
        "frames": processed,
        "frames_with_pose": frames_with_pose,
        "pid": os.getpid(),
        "pose_file": str(pose_file),
    }


def render_skeleton_video(
    video_path: str | Path,
    output_path: str | Path,
    work_dir: str | Path,
    workers: int = 2,
    model_name: str = DEFAULT_MODEL,
    imgsz: int = 512,
    conf: float = 0.25,
    max_seconds: float | None = 15.0,
    batch_size: int = 8,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Render a silent MP4 with a pose skeleton on every frame of a video segment.

    Frame decoding, pose inference, and video encoding are an export workflow, not
    part of the CPU benchmark timings. Pose inference is distributed across worker
    processes, and annotated frames are reassembled in their original order.
    """
    import shutil
    import cv2

    source_path = Path(video_path)
    target_path = Path(output_path)
    work_root = Path(work_dir)
    frame_dir = work_root / "source_frames"
    annotated_dir = work_root / "annotated_frames"
    pose_dir = work_root / "pose_chunks"
    pose_data_path = target_path.with_name(target_path.stem + "_poses.json")
    frame_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)
    pose_dir.mkdir(parents=True, exist_ok=True)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise ValueError("OpenCV could not open this video. Try an MP4 encoded with H.264.")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not fps or fps <= 0:
        fps = 30.0
    reported_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    reported_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    max_frame_count = None
    if max_seconds is not None:
        if float(max_seconds) <= 0:
            capture.release()
            raise ValueError("Maximum render duration must be greater than zero.")
        max_frame_count = max(1, int(float(max_seconds) * fps))

    frame_paths: list[str] = []
    frame_index = 0
    width, height = reported_width, reported_height
    try:
        while max_frame_count is None or frame_index < max_frame_count:
            ok, frame = capture.read()
            if not ok:
                break
            if width <= 0 or height <= 0:
                height, width = frame.shape[:2]
            frame_path = frame_dir / f"frame_{frame_index:08d}.jpg"
            if not cv2.imwrite(
                str(frame_path), frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 94],
            ):
                raise RuntimeError(f"Could not write source frame {frame_index}.")
            frame_paths.append(str(frame_path))
            frame_index += 1
    finally:
        capture.release()

    if not frame_paths:
        raise ValueError("No video frames were decoded for skeleton rendering.")
    if width <= 0 or height <= 0:
        first = cv2.imread(frame_paths[0])
        if first is None:
            raise RuntimeError("Could not read the first extracted source frame.")
        height, width = first.shape[:2]

    if progress_callback:
        progress_callback(
            f"Decoded {len(frame_paths)} consecutive frames at {fps:.3f} FPS "
            f"({len(frame_paths) / fps:.2f} seconds)."
        )

    effective_workers = min(max(1, int(workers)), len(frame_paths))
    chunks = _balanced_chunks(frame_paths, effective_workers)
    ensure_model_cached(model_name)
    if progress_callback:
        progress_callback(
            f"Running pose inference on every frame with {effective_workers} CPU worker(s)…"
        )

    context = mp.get_context("spawn")
    worker_summaries: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=effective_workers,
        mp_context=context,
        initializer=_init_worker,
        initargs=(model_name, int(imgsz), float(conf)),
    ) as executor:
        futures = [
            executor.submit(_annotate_video_chunk, chunk, str(annotated_dir), str(pose_dir), batch_size)
            for chunk in chunks
        ]
        for future in futures:
            summary = future.result()
            worker_summaries.append(summary)
            if progress_callback:
                progress_callback(
                    f"Worker process {summary['pid']} annotated {summary['frames']} frame(s)."
                )

    # Prefer H.264 for reliable in-browser playback. Docker installs FFmpeg; native
    # Windows runs fall back to OpenCV's MP4V writer when FFmpeg is unavailable.
    import subprocess

    ffmpeg_path = shutil.which("ffmpeg")
    output_codec = "MPEG-4 Part 2 (MP4V) fallback"
    output_width, output_height = width, height
    if ffmpeg_path:
        image_pattern = str(annotated_dir / "annotated_%08d.jpg")
        ffmpeg_command = [
            ffmpeg_path, "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", f"{fps:.9f}",
            "-start_number", "0",
            "-i", image_pattern,
            "-frames:v", str(len(frame_paths)),
            "-an",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(target_path),
        ]
        conversion = subprocess.run(
            ffmpeg_command, capture_output=True, text=True, check=False
        )
        if conversion.returncode == 0 and target_path.exists() and target_path.stat().st_size > 0:
            output_codec = "H.264 (libx264)"
            output_width = width + (width % 2)
            output_height = height + (height % 2)
        else:
            target_path.unlink(missing_ok=True)
            if progress_callback:
                detail = conversion.stderr.strip().splitlines()[-1] if conversion.stderr.strip() else "unknown FFmpeg error"
                progress_callback(f"H.264 encoding unavailable ({detail}); falling back to MP4V.")

    if output_codec.startswith("MPEG-4"):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(target_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(
                "Could not create the output MP4. FFmpeg H.264 encoding and OpenCV MP4V "
                "fallback both failed."
            )
        try:
            for index in range(len(frame_paths)):
                annotated_path = annotated_dir / f"annotated_{index:08d}.jpg"
                annotated_frame = cv2.imread(str(annotated_path))
                if annotated_frame is None:
                    raise RuntimeError(f"Annotated frame {index} is missing or unreadable.")
                if annotated_frame.shape[1] != width or annotated_frame.shape[0] != height:
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                writer.write(annotated_frame)
        finally:
            writer.release()

    if not target_path.exists() or target_path.stat().st_size == 0:
        raise RuntimeError("The annotated MP4 was not created successfully.")

    # Merge per-worker landmarks in chronological order. The pose JSON is kept
    # next to the MP4 for the separate figure-4 contact review tool.
    merged_pose_frames: list[dict[str, Any]] = []
    for summary in worker_summaries:
        pose_file = Path(summary["pose_file"])
        if pose_file.exists():
            merged_pose_frames.extend(json.loads(pose_file.read_text(encoding="utf-8")))
    merged_pose_frames.sort(key=lambda item: int(item.get("frame_index", 0)))
    pose_data_path.write_text(
        json.dumps(merged_pose_frames, separators=(",", ":")), encoding="utf-8"
    )

    # Keep the MP4 and compact pose data; discard intermediate JPEGs and chunks.
    shutil.rmtree(frame_dir, ignore_errors=True)
    shutil.rmtree(annotated_dir, ignore_errors=True)
    shutil.rmtree(pose_dir, ignore_errors=True)
    if progress_callback:
        progress_callback(f"Skeleton video ready: {target_path.name}")

    return {
        "output_path": str(target_path),
        "pose_data_path": str(pose_data_path),
        "pose_frames": len(merged_pose_frames),
        "frames": len(frame_paths),
        "frames_with_pose": sum(item["frames_with_pose"] for item in worker_summaries),
        "fps": fps,
        "duration_seconds": len(frame_paths) / fps,
        "width": output_width,
        "height": output_height,
        "output_codec": output_codec,
        "requested_workers": int(workers),
        "effective_workers": effective_workers,
        "worker_processes": worker_summaries,
        "model_name": model_name,
        "imgsz": int(imgsz),
        "confidence": float(conf),
        "audio_included": False,
        "render_mode": "Every decoded frame is annotated; frame order, source FPS, and source resolution are preserved.",
    }


def benchmark_worker_counts(
    image_paths: list[str],
    worker_counts: list[int],
    model_name: str = DEFAULT_MODEL,
    imgsz: int = 512,
    conf: float = 0.25,
    repeats: int = 2,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Benchmark sequential (1 process) and multi-process CPU inference.

    Model loading and worker warm-up inference(s) are timed separately as startup time.
    The reported inference time includes task dispatch, inference, and result
    collection. Every process uses one PyTorch intra-op thread to limit
    oversubscription and make process-count comparisons interpretable.
    """
    if not image_paths:
        raise ValueError("No extracted frames were provided.")
    if 1 not in worker_counts:
        raise ValueError("Include 1 worker as the sequential baseline.")

    unique_counts = sorted({int(n) for n in worker_counts if int(n) >= 1})
    if not unique_counts:
        raise ValueError("Choose at least one valid worker count.")

    rows_by_worker: dict[int, dict[str, Any]] = {}
    details_by_worker: dict[int, dict[str, Any]] = {}
    max_available = max(1, len(image_paths))

    for requested_workers in unique_counts:
        workers = min(requested_workers, max_available)
        if progress_callback:
            progress_callback(f"Starting {workers}-worker CPU benchmark…")

        context = mp.get_context("spawn")
        startup_start = time.perf_counter()
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_init_worker,
            initargs=(model_name, imgsz, conf),
        ) as executor:
            # Ensure every process is initialized and warmed before timing.
            seen_pids: set[int] = set()
            attempts = 0
            max_attempts = max(8, workers * 8)
            while len(seen_pids) < workers and attempts < max_attempts:
                batch_size = max(workers, (workers - len(seen_pids)) * 2)
                futures = [
                    executor.submit(_warmup_worker, image_paths[i % len(image_paths)])
                    for i in range(batch_size)
                ]
                for future in futures:
                    seen_pids.add(future.result())
                attempts += batch_size
            if len(seen_pids) < workers:
                raise RuntimeError(
                    f"Could only initialize {len(seen_pids)} of {workers} workers. "
                    "Try fewer workers or close other applications."
                )
            startup_seconds = time.perf_counter() - startup_start

            chunks = _balanced_chunks(image_paths, workers)
            repeat_seconds: list[float] = []
            last_outputs: list[dict[str, Any]] = []
            all_previews: list[dict[str, Any]] = []

            for repeat_index in range(max(1, int(repeats))):
                started = time.perf_counter()
                futures = [executor.submit(_process_chunk, chunk) for chunk in chunks]
                outputs = [future.result() for future in futures]
                elapsed = time.perf_counter() - started
                repeat_seconds.append(elapsed)
                last_outputs = outputs
                if progress_callback:
                    progress_callback(
                        f"{workers} worker(s): completed repeat {repeat_index + 1}/ {max(1, int(repeats))}."
                    )

            # Render one representative overlay per chunk after timing. This
            # keeps preview drawing from biasing worker-count comparisons.
            preview_futures = [executor.submit(_render_preview, chunk[0]) for chunk in chunks]
            all_previews = [future.result() for future in preview_futures]

        median_seconds = statistics.median(repeat_seconds)
        rows_by_worker[requested_workers] = {
            "workers": requested_workers,
            "effective_workers": workers,
            "startup_seconds": startup_seconds,
            "median_seconds": median_seconds,
            "min_seconds": min(repeat_seconds),
            "max_seconds": max(repeat_seconds),
            "throughput_fps": len(image_paths) / median_seconds if median_seconds > 0 else 0.0,
            "repeat_seconds": repeat_seconds,
        }

        all_keypoint_rows: list[dict[str, Any]] = []
        all_frame_stats: list[dict[str, int]] = []
        for output in last_outputs:
            all_keypoint_rows.extend(output["rows"])
            all_frame_stats.extend(output["frame_stats"])
        frame_stats_sorted = sorted(all_frame_stats, key=lambda x: x["frame_index"])
        output_frame_count = sum(int(output.get("frames", 0)) for output in last_outputs)
        frame_count_matches_input = (
            output_frame_count == len(image_paths)
            and len(frame_stats_sorted) == len(image_paths)
        )
        if not frame_count_matches_input:
            raise RuntimeError(
                f"Correctness check failed for {requested_workers} worker(s): "
                f"expected {len(image_paths)} frames, got {output_frame_count}."
            )
        rows_by_worker[requested_workers]["output_frame_count"] = output_frame_count
        rows_by_worker[requested_workers]["frame_count_matches_input"] = frame_count_matches_input
        details_by_worker[requested_workers] = {
            "keypoint_rows": all_keypoint_rows,
            "frame_stats": frame_stats_sorted,
            "previews": sorted(all_previews, key=lambda x: x["frame_index"]),
            "correctness": {
                "input_frames": len(image_paths),
                "output_frames": output_frame_count,
                "frame_count_matches_input": frame_count_matches_input,
                "keypoint_rows": len(all_keypoint_rows),
            },
        }

    baseline = rows_by_worker[1]["median_seconds"]
    for requested_workers, metrics in rows_by_worker.items():
        speedup = baseline / metrics["median_seconds"] if metrics["median_seconds"] > 0 else 0.0
        metrics["speedup"] = speedup
        metrics["parallel_efficiency_pct"] = (
            (speedup / metrics["effective_workers"]) * 100.0
            if metrics["effective_workers"] > 0 else 0.0
        )

    return {
        "metrics": [rows_by_worker[n] for n in sorted(rows_by_worker)],
        "details": details_by_worker,
        "baseline_seconds": baseline,
        "model_name": model_name,
        "imgsz": imgsz,
        "conf": conf,
        "repeats": max(1, int(repeats)),
        "benchmark_scope": (
            "CPU inference only; frame extraction and model startup/worker warm-up are excluded. "
            "Timed region includes process task dispatch and result collection."
        ),
    }
