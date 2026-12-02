"""Standalone runner for exporting a full frame-by-frame skeleton video."""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from engine import DEFAULT_MODEL, render_skeleton_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a sprint video with AI pose skeletons")
    parser.add_argument("--config", required=True, help="Path to JSON render configuration")
    parser.add_argument("--output", required=True, help="Path to write JSON render metadata")
    args = parser.parse_args()

    try:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        max_seconds = config.get("max_seconds", 15.0)
        result = render_skeleton_video(
            video_path=config["video_path"],
            output_path=config["output_path"],
            work_dir=config["work_dir"],
            workers=int(config.get("workers", 2)),
            model_name=config.get("model_name", DEFAULT_MODEL),
            imgsz=int(config.get("imgsz", 512)),
            conf=float(config.get("confidence", 0.25)),
            max_seconds=None if max_seconds is None else float(max_seconds),
            batch_size=int(config.get("batch_size", 8)),
            progress_callback=lambda message: print(message, flush=True),
        )
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        print(f"VIDEO_RESULT_WRITTEN: {args.output}", flush=True)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
