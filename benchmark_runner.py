"""Standalone command-line runner; keeps multiprocessing outside Streamlit."""
from __future__ import annotations

import argparse
import base64
import json
import sys
import traceback
from pathlib import Path

from engine import DEFAULT_MODEL, benchmark_worker_counts, ensure_model_cached
from hpc_system import ResourceSampler, get_runtime_telemetry


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SprintVision CPU inference benchmarks")
    parser.add_argument("--config", required=True, help="Path to JSON benchmark config")
    parser.add_argument("--output", required=True, help="Path to write JSON benchmark results")
    args = parser.parse_args()

    try:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        frame_paths = config["frame_paths"]
        model_name = config.get("model_name", DEFAULT_MODEL)
        imgsz = int(config.get("imgsz", 512))
        confidence = float(config.get("confidence", 0.25))
        worker_counts = [int(n) for n in config["worker_counts"]]
        repeats = int(config.get("repeats", 3))

        print("Preparing pretrained pose model cache…", flush=True)
        ensure_model_cached(model_name)
        print("Model cache ready. Starting CPU worker benchmark…", flush=True)

        runtime_before = get_runtime_telemetry()
        sampler = ResourceSampler(interval_seconds=0.25)
        sampler.start()
        try:
            result = benchmark_worker_counts(
                image_paths=frame_paths,
                worker_counts=worker_counts,
                model_name=model_name,
                imgsz=imgsz,
                conf=confidence,
                repeats=repeats,
                progress_callback=lambda message: print(message, flush=True),
            )
        finally:
            resource_telemetry = sampler.stop()
        result["runtime_before_benchmark"] = runtime_before
        result["system_telemetry"] = resource_telemetry
        result["run_manifest"] = {
            "model_name": model_name,
            "image_size": imgsz,
            "confidence_threshold": confidence,
            "requested_worker_counts": worker_counts,
            "repeats": repeats,
            "input_frame_count": len(frame_paths),
            "benchmark_scope": result.get("benchmark_scope"),
        }

        # The UI needs annotated previews. Encode their bytes into JSON-safe strings.
        for worker_key, detail in result["details"].items():
            for preview in detail["previews"]:
                preview["jpeg_b64"] = base64.b64encode(preview.pop("jpeg")).decode("ascii")

        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"RESULT_WRITTEN: {args.output}", flush=True)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
