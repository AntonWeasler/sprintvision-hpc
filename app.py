from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from engine import DEFAULT_MODEL, extract_video_frames
from form_analysis import add_manual_contact_events, analyze_figure4_contacts
from portrait_converter import convert_to_portrait
from hpc_system import get_runtime_telemetry, bytes_to_gib, build_hpc_report_markdown

st.set_page_config(
    page_title="Sprint Lab",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.05rem; padding-bottom: 2.5rem; max-width: 1320px;}
      .sv-eyebrow {font-size: .76rem; letter-spacing: .14em; text-transform: uppercase;
                    opacity: .62; margin-bottom: .35rem;}
      .sv-title {font-size: 2.2rem; font-weight: 650; letter-spacing: -.045em;
                 line-height: 1.05; margin: 0;}
      .sv-subtitle {font-size: .98rem; opacity: .68; margin-top: .5rem; max-width: 760px;}
      .sv-rule {height: 1px; background: rgba(128,128,128,.28); margin: 1.1rem 0 1.25rem 0;}
      .sv-note {font-size: .86rem; opacity: .72;}
      div[data-testid="stMetric"] {background: rgba(128,128,128,.055); padding: 12px 14px;
                                     border: 1px solid rgba(128,128,128,.14); border-radius: 8px;}
      div[data-testid="stDataFrame"] {border: 1px solid rgba(128,128,128,.18); border-radius: 8px;}
      .stButton button, .stDownloadButton button {border-radius: 6px;}
      h1, h2, h3 {letter-spacing: -.025em;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="sv-eyebrow">Sprint video workspace · athlete review · CPU performance study</div>
    <h1 class="sv-title">Sprint Lab</h1>
    <div class="sv-subtitle">Review sprint footage, export vertical clips, inspect the figure-4 position at possible contacts, and benchmark parallel pose processing.</div>
    <div class="sv-rule"></div>
    """,
    unsafe_allow_html=True,
)


def _read_frame(path: str, time_s: float = 0.0):
    """Read one frame for calibration/review thumbnails."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(time_s)) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return frame


def _frame_with_ground_line(path: str, time_s: float, ground_line_pct: float):
    import cv2

    frame = _read_frame(path, time_s)
    if frame is None:
        return None
    height, width = frame.shape[:2]
    y = int(height * float(ground_line_pct) / 100.0)
    cv2.line(frame, (0, y), (width - 1, y), (0, 170, 255), max(2, height // 360))
    cv2.putText(frame, "GROUND LINE", (18, max(28, y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, max(.55, height / 1300),
                (0, 170, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _snapshot_with_label(path: str, time_s: float, ground_line_pct: float):
    import cv2

    frame = _frame_with_ground_line(path, time_s, ground_line_pct)
    return frame


with st.sidebar:
    st.header("Analysis settings")
    st.caption("CPU-only mode for comparable worker benchmarks.")
    frame_stride = st.select_slider(
        "Sample every Nth frame",
        options=[1, 2, 3, 4, 5, 6],
        value=3,
        help="A stride of 3 processes every third decoded frame.",
    )
    max_frames = st.slider(
        "Maximum sampled frames",
        min_value=30,
        max_value=240,
        value=120,
        step=30,
    )
    imgsz = st.select_slider(
        "Pose model resolution",
        options=[320, 416, 512, 640],
        value=512,
        help="Higher resolution may preserve more detail but generally costs more compute.",
    )
    confidence = st.slider(
        "Keypoint confidence threshold",
        min_value=0.10,
        max_value=0.60,
        value=0.25,
        step=0.05,
    )
    worker_counts = st.multiselect(
        "CPU worker counts",
        options=[1, 2, 4, 8],
        default=[1, 2, 4],
        help="1 worker is the sequential baseline. Other counts use separate processes.",
    )
    repeats = st.select_slider("Repeats per worker count", options=[1, 2, 3, 5], value=3)
    st.divider()
    st.subheader("Skeleton export")
    render_workers = st.selectbox(
        "Video rendering CPU workers",
        options=[1, 2, 4],
        index=1,
        help="Each worker loads its own pose model copy. Start with 2 workers.",
    )
    render_duration_label = st.selectbox(
        "Video segment to annotate",
        options=["First 15 seconds", "First 30 seconds", "Entire clip"],
        index=0,
    )
    render_max_seconds = {
        "First 15 seconds": 15.0,
        "First 30 seconds": 30.0,
        "Entire clip": None,
    }[render_duration_label]
    st.caption("The export runs pose estimation on every frame in the selected segment.")
    st.divider()
    st.caption(f"Pose model: `{DEFAULT_MODEL}`")
    st.caption("Each process uses one PyTorch CPU thread to reduce oversubscription.")
    st.caption("The benchmark runs in a separate Python process so Streamlit reruns do not own the worker pool.")

uploaded_video = st.file_uploader(
    "Upload a sprint video",
    type=["mp4", "mov", "avi", "mkv", "m4v"],
    help="A side-on or three-quarter view with the athlete's full body visible is useful for inspecting the pose overlay.",
)

if uploaded_video is not None:
    upload_signature = (uploaded_video.name, uploaded_video.size)
    if st.session_state.get("sprintvision_upload_signature") != upload_signature:
        st.session_state.pop("sprintvision_result", None)
        st.session_state.pop("sprintvision_form_events", None)
        st.session_state.pop("sprintvision_form_review", None)
        st.session_state.pop("sprintvision_contact_editor", None)
        previous_export = st.session_state.pop("sprintvision_skeleton_export", None)
        if previous_export:
            shutil.rmtree(previous_export.get("export_dir", ""), ignore_errors=True)
        previous_portrait = st.session_state.pop("sprintvision_portrait_export", None)
        if previous_portrait:
            shutil.rmtree(previous_portrait.get("export_dir", ""), ignore_errors=True)
        st.session_state["sprintvision_upload_signature"] = upload_signature
    video_col, details_col = st.columns([1.4, 1])
    with video_col:
        st.video(uploaded_video)
    with details_col:
        st.write("**Video selected**")
        st.write(uploaded_video.name)
        st.write(f"{uploaded_video.size / (1024 * 1024):.1f} MB")
        st.info(
            "The app samples frames from the video first. Video decoding is not included "
            "in the timed CPU pose-processing benchmark."
        )

    st.markdown("#### Skeleton video")
    st.caption(
        "This export annotates every frame in "
        f"the selected segment ({render_duration_label.lower()}) and preserves source "
        "frame rate and resolution. Skeleton exports are silent; the portrait converter can preserve source audio."
    )
    generate_video_clicked = st.button(
        "Generate skeleton video",
        type="secondary",
        use_container_width=True,
    )
else:
    generate_video_clicked = False

if generate_video_clicked and uploaded_video is not None:
    st.session_state.pop("sprintvision_form_events", None)
    st.session_state.pop("sprintvision_form_review_config", None)
    st.session_state.pop("sprintvision_contact_editor", None)
    old_portrait = st.session_state.pop("sprintvision_portrait_export", None)
    if old_portrait:
        shutil.rmtree(old_portrait.get("export_dir", ""), ignore_errors=True)
    previous_export = st.session_state.pop("sprintvision_skeleton_export", None)
    if previous_export:
        shutil.rmtree(previous_export.get("export_dir", ""), ignore_errors=True)
    export_dir = Path(tempfile.mkdtemp(prefix="sprintvision_skeleton_"))
    export_video_path = export_dir / "sprintvision_skeleton.mp4"
    status = st.status("Preparing frame-by-frame skeleton video…", expanded=True)
    try:
        input_suffix = Path(uploaded_video.name).suffix or ".mp4"
        input_video_path = export_dir / f"input_video{input_suffix}"
        input_video_path.write_bytes(uploaded_video.getbuffer())
        config_path = export_dir / "video_config.json"
        output_metadata_path = export_dir / "video_result.json"
        config_path.write_text(
            json.dumps({
                "video_path": str(input_video_path),
                "output_path": str(export_video_path),
                "work_dir": str(export_dir / "work"),
                "workers": int(render_workers),
                "model_name": DEFAULT_MODEL,
                "imgsz": int(imgsz),
                "confidence": float(confidence),
                "max_seconds": render_max_seconds,
                "batch_size": 8,
            }),
            encoding="utf-8",
        )

        runner_path = Path(__file__).with_name("video_runner.py")
        runner_command = [
            sys.executable, str(runner_path),
            "--config", str(config_path),
            "--output", str(output_metadata_path),
        ]
        runner_cwd = Path(
            os.environ.get("SPRINTVISION_WORKDIR", str(Path(__file__).parent))
        )
        runner_cwd.mkdir(parents=True, exist_ok=True)
        process = subprocess.Popen(
            runner_command,
            cwd=str(runner_cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        runner_log: list[str] = []
        assert process.stdout is not None
        for line in process.stdout:
            clean_line = line.rstrip()
            if clean_line:
                runner_log.append(clean_line)
                status.write(clean_line)
        return_code = process.wait()
        if return_code != 0 or not output_metadata_path.exists() or not export_video_path.exists():
            raise RuntimeError(
                "Skeleton video renderer failed. Last output:\n" + "\n".join(runner_log[-20:])
            )
        metadata = json.loads(output_metadata_path.read_text(encoding="utf-8"))
        # The uploaded source and temporary configuration are no longer needed.
        input_video_path.unlink(missing_ok=True)
        config_path.unlink(missing_ok=True)
        output_metadata_path.unlink(missing_ok=True)
        st.session_state["sprintvision_skeleton_export"] = {
            "video_path": str(export_video_path),
            "export_dir": str(export_dir),
            "metadata": metadata,
        }
        status.update(label="Skeleton video generated", state="complete", expanded=False)
    except Exception as exc:
        shutil.rmtree(export_dir, ignore_errors=True)
        status.update(label="Skeleton video export failed", state="error", expanded=True)
        st.exception(exc)

skeleton_export = st.session_state.get("sprintvision_skeleton_export")
if skeleton_export and Path(skeleton_export["video_path"]).exists():
    st.divider()
    st.subheader("Skeleton video output")
    video_metadata = skeleton_export["metadata"]
    export_path = Path(skeleton_export["video_path"])
    export_bytes = export_path.read_bytes()
    meta_cols = st.columns(4)
    meta_cols[0].metric("Frames annotated", f"{video_metadata['frames']:,}")
    meta_cols[1].metric("Frames with pose", f"{video_metadata['frames_with_pose']:,}")
    meta_cols[2].metric("Output duration", f"{video_metadata['duration_seconds']:.2f} s")
    meta_cols[3].metric("CPU workers", str(video_metadata["effective_workers"]))
    st.video(export_bytes)
    st.download_button(
        "Download skeleton MP4",
        data=export_bytes,
        file_name="sprintvision_skeleton.mp4",
        mime="video/mp4",
        type="primary",
        use_container_width=True,
    )
    st.caption(
        f"{video_metadata['width']}×{video_metadata['height']} · "
        f"{video_metadata['fps']:.2f} FPS · {video_metadata['output_codec']} · "
        "Every frame in the selected segment was inferred · Audio is not included."
    )
    if video_metadata["frames_with_pose"] == 0:
        st.warning(
            "No human pose was detected in this segment. Try a clearer full-body view, "
            "increase pose-model resolution, or lower the keypoint confidence threshold."
        )


# -----------------------------------------------------------------------------
# Portrait converter: source clip or generated skeleton clip -> 9:16 MP4.
# -----------------------------------------------------------------------------
if uploaded_video is not None:
    st.divider()
    st.subheader("Portrait converter")
    st.caption(
        "Create a vertical 9:16 version for phone review or sharing. The full-frame "
        "layout is recommended for sprint footage because it avoids cropping off the athlete."
    )
    source_choices = ["Original uploaded video"]
    if skeleton_export and Path(skeleton_export["video_path"]).exists():
        source_choices.append("Skeleton-overlay video")
    portrait_col1, portrait_col2, portrait_col3 = st.columns([1.2, 1, 1])
    with portrait_col1:
        portrait_source = st.selectbox("Video to convert", source_choices, key="portrait_source")
    with portrait_col2:
        portrait_mode = st.selectbox(
            "Portrait layout",
            ["Blurred background + full frame", "Crop to fill"],
            help="Full frame keeps the complete running action visible. Crop to fill cuts off the sides of landscape footage.",
            key="portrait_mode",
        )
    with portrait_col3:
        portrait_resolution = st.selectbox(
            "Output size", ["720 × 1280", "1080 × 1920"], index=1, key="portrait_resolution"
        )
    crop_x_pct = 50
    if portrait_mode == "Crop to fill":
        crop_x_pct = st.slider(
            "Horizontal crop position", 0, 100, 50,
            help="0 = left side, 50 = centre, 100 = right side.",
            key="portrait_crop_x",
        )
    portrait_clicked = st.button("Convert to portrait MP4", use_container_width=True)
    if portrait_clicked:
        old_portrait = st.session_state.pop("sprintvision_portrait_export", None)
        if old_portrait:
            shutil.rmtree(old_portrait.get("export_dir", ""), ignore_errors=True)
        portrait_dir = Path(tempfile.mkdtemp(prefix="sprintvision_portrait_"))
        try:
            if portrait_source == "Skeleton-overlay video" and skeleton_export:
                portrait_input = Path(skeleton_export["video_path"])
                source_has_audio = False
            else:
                suffix = Path(uploaded_video.name).suffix or ".mp4"
                portrait_input = portrait_dir / f"source{suffix}"
                portrait_input.write_bytes(uploaded_video.getbuffer())
                source_has_audio = None
            portrait_output = portrait_dir / "sprintvision_portrait.mp4"
            out_w, out_h = (720, 1280) if portrait_resolution.startswith("720") else (1080, 1920)
            with st.spinner("Converting video to 9:16…"):
                portrait_metadata = convert_to_portrait(
                    input_path=portrait_input,
                    output_path=portrait_output,
                    mode=portrait_mode,
                    width=out_w,
                    height=out_h,
                    crop_x=float(crop_x_pct) / 100.0,
                )
            st.session_state["sprintvision_portrait_export"] = {
                "video_path": str(portrait_output),
                "export_dir": str(portrait_dir),
                "metadata": portrait_metadata,
                "source_has_audio": bool(portrait_metadata.get("audio_present", source_has_audio)),
            }
        except Exception as exc:
            shutil.rmtree(portrait_dir, ignore_errors=True)
            st.error(f"Portrait conversion failed: {exc}")

    portrait_result = st.session_state.get("sprintvision_portrait_export")
    if portrait_result and Path(portrait_result["video_path"]).exists():
        st.markdown("**Vertical export**")
        portrait_bytes = Path(portrait_result["video_path"]).read_bytes()
        portrait_meta = portrait_result["metadata"]
        pcol1, pcol2, pcol3 = st.columns(3)
        pcol1.metric("Frame", f"{portrait_meta['width']} × {portrait_meta['height']}")
        pcol2.metric("Aspect ratio", "9:16")
        pcol3.metric("Audio", "Preserved" if portrait_result["source_has_audio"] else "Silent source")
        st.video(portrait_bytes)
        st.download_button(
            "Download portrait MP4",
            data=portrait_bytes,
            file_name="sprintvision_portrait.mp4",
            mime="video/mp4",
            type="primary",
            use_container_width=True,
        )
        st.caption(
            "The converter re-encodes video as H.264. Original-video conversion carries "
            "the audio track across when one is present; skeleton exports are currently silent."
        )

# -----------------------------------------------------------------------------
# Figure-4 power-position review at possible stance-foot contact events.
# -----------------------------------------------------------------------------
if uploaded_video is not None:
    st.divider()
    st.subheader("Figure-4 power-position review")
    st.caption(
        "At each possible stance-foot contact, inspect the opposite leg: knee bend, "
        "front-side knee position, and ankle folded behind the knee. These checks are "
        "configurable visual cues, not a universal pass/fail standard. Use a clip with "
        "one clearly visible runner; for multiple people, the largest pose detection is followed frame by frame."
    )
    if not skeleton_export or not Path(skeleton_export["video_path"]).exists():
        st.info("Generate the skeleton video first. The same frame-by-frame pose data is used for the contact review.")
    else:
        pose_data_value = skeleton_export["metadata"].get("pose_data_path")
        pose_data_path = Path(pose_data_value) if pose_data_value else None
        if pose_data_path is None or not pose_data_path.is_file():
            st.warning("This skeleton export has no saved pose landmarks. Generate a new skeleton video with this version.")
        else:
            form_meta = skeleton_export["metadata"]
            form_duration = max(0.1, float(form_meta["duration_seconds"]))
            settings_col, calibration_col = st.columns([1, 1.2])
            with settings_col:
                with st.form("figure4_settings"):
                    st.markdown("**Contact calibration**")
                    ground_line_pct = st.slider(
                        "Track surface line (% from top)", 55.0, 99.0, 91.0, 0.5,
                        help="Move this line to the visible track surface. It is used to identify low, relatively stable ankle positions.",
                    )
                    contact_band_pct = st.slider(
                        "Ankle contact band above line (%)", 3.0, 20.0, 10.0, 0.5,
                        help="How far above the track line the ankle keypoint may be when the foot is near the ground.",
                    )
                    max_vertical_speed = st.slider(
                        "Maximum vertical ankle movement (frame-heights/second)",
                        0.2, 3.0, 1.5, 0.1,
                        help="Lower values are stricter and may miss quick contacts; higher values may add false candidates.",
                    )
                    run_direction = st.selectbox("Running direction", ["Left to right", "Right to left"])
                    st.markdown("**Your figure-4 cue settings**")
                    knee_range = st.slider(
                        "Opposite-leg knee flexion target (degrees)",
                        20, 160, (55, 135), 5,
                        help="The knee bend target is configurable. Agree on the range with your coach rather than treating it as universal.",
                    )
                    require_front_knee = st.checkbox("Require swing knee ahead of hip", value=True)
                    require_ankle_fold = st.checkbox("Require swing ankle behind knee", value=True)
                    st.markdown("**Optional manual touchdown markers**")
                    manual_left_times_text = st.text_input(
                        "Left-foot touchdown times (seconds)", placeholder="0.42, 1.18"
                    )
                    manual_right_times_text = st.text_input(
                        "Right-foot touchdown times (seconds)", placeholder="0.71, 1.46"
                    )
                    calibration_time = st.slider(
                        "Preview time (seconds)", 0.0, float(form_duration),
                        min(float(form_duration / 2), float(form_duration)), 0.1,
                    )
                    analyze_contacts_clicked = st.form_submit_button(
                        "Find possible contacts + review figure-4 position", use_container_width=True
                    )
            with calibration_col:
                st.markdown("**Ground-line calibration**")
                preview_rgb = _frame_with_ground_line(
                    skeleton_export["video_path"], calibration_time, ground_line_pct
                )
                if preview_rgb is not None:
                    st.image(preview_rgb, use_container_width=True)
                else:
                    st.caption("Could not read the selected preview frame.")
                st.caption(
                    "Use a fixed side-on camera where the track surface appears as one "
                    "roughly horizontal line. The ankle point is only a proxy for foot contact. "
                    "Use the manual time fields when you can identify forefoot touchdown more accurately by eye."
                )

            if analyze_contacts_clicked:
                try:
                    pose_frames = json.loads(pose_data_path.read_text(encoding="utf-8"))
                    events = analyze_figure4_contacts(
                        pose_frames=pose_frames,
                        fps=float(form_meta["fps"]),
                        image_width=int(form_meta["width"]),
                        image_height=int(form_meta["height"]),
                        ground_line_pct=float(ground_line_pct),
                        contact_band_pct=float(contact_band_pct),
                        max_vertical_speed_h_per_s=float(max_vertical_speed),
                        run_direction=run_direction,
                        knee_flexion_min=float(knee_range[0]),
                        knee_flexion_max=float(knee_range[1]),
                        min_forward_ratio=0.0 if require_front_knee else -0.25,
                        min_tuck_ratio=0.0 if require_ankle_fold else -0.25,
                    )
                    def _parse_times(raw_text: str) -> list[float]:
                        values = []
                        for token in raw_text.replace(";", ",").split(","):
                            token = token.strip()
                            if token:
                                values.append(float(token))
                        return values
                    manual_events = []
                    for side, raw_text in (("left", manual_left_times_text), ("right", manual_right_times_text)):
                        times = _parse_times(raw_text)
                        if times:
                            manual_events.extend(add_manual_contact_events(
                                pose_frames=pose_frames,
                                manual_times=times,
                                stance_side=side,
                                fps=float(form_meta["fps"]),
                                image_height=int(form_meta["height"]),
                                run_direction=run_direction,
                                knee_flexion_min=float(knee_range[0]),
                                knee_flexion_max=float(knee_range[1]),
                                min_forward_ratio=0.0 if require_front_knee else -0.25,
                                min_tuck_ratio=0.0 if require_ankle_fold else -0.25,
                            ))
                    manual_keys = {(e["frame_index"], e["stance_side"]) for e in manual_events}
                    events = [e for e in events if (e["frame_index"], e["stance_side"]) not in manual_keys]
                    events.extend(manual_events)
                    events.sort(key=lambda e: (e["frame_index"], e["stance_side"]))
                    st.session_state.pop("sprintvision_contact_editor", None)
                    st.session_state["sprintvision_form_events"] = events
                    st.session_state["sprintvision_form_review_config"] = {
                        "ground_line_pct": float(ground_line_pct),
                        "run_direction": run_direction,
                        "pose_data_path": str(pose_data_path),
                    }
                except Exception as exc:
                    st.error(f"Contact analysis failed: {exc}")

            saved_events = st.session_state.get("sprintvision_form_events")
            if saved_events is not None:
                if not saved_events:
                    st.warning(
                        "No possible contact events were found with these settings. "
                        "Adjust the track line/contact band, check the running direction, "
                        "or use a clearer side-on clip."
                    )
                else:
                    st.markdown("**Contact-by-contact review**")
                    event_df = pd.DataFrame(saved_events)
                    show_columns = [
                        "include", "time_s", "frame_index", "stance_side", "swing_side", "contact_proxy_score",
                        "swing_knee_flexion_deg", "knee_forward_torso_ratio",
                        "ankle_tucked_torso_ratio", "cue_checks_passed", "cue_status",
                    ]
                    edited_events = st.data_editor(
                        event_df[show_columns],
                        use_container_width=True,
                        hide_index=True,
                        disabled=[c for c in show_columns if c != "include"],
                        column_config={
                            "include": st.column_config.CheckboxColumn("Keep event", default=True),
                            "time_s": st.column_config.NumberColumn("Time (s)", format="%.3f"),
                            "contact_proxy_score": st.column_config.NumberColumn("Contact proxy score", format="%.2f"),
                            "swing_knee_flexion_deg": st.column_config.NumberColumn("Swing knee flexion°", format="%.1f"),
                            "knee_forward_torso_ratio": st.column_config.NumberColumn("Knee forward / torso", format="%.2f"),
                            "ankle_tucked_torso_ratio": st.column_config.NumberColumn("Ankle fold / torso", format="%.2f"),
                        },
                        key="sprintvision_contact_editor",
                    )
                    kept = edited_events[edited_events["include"] == True].copy()  # noqa: E712
                    if not kept.empty:
                        kept["figure4_checks"] = kept["cue_checks_passed"].astype(str) + "/3"
                        matches = int((kept["cue_checks_passed"] == 3).sum())
                        review_cols = st.columns(3)
                        review_cols[0].metric("Kept contact candidates", len(kept))
                        review_cols[1].metric("3/3 cue matches", matches)
                        review_cols[2].metric("Needs review", len(kept) - matches)
                        kept_indices = edited_events.index[edited_events["include"] == True]  # noqa: E712
                        report = event_df.loc[kept_indices].copy()
                        if "swing_knee_flexion_deg" in kept.columns and kept["swing_knee_flexion_deg"].notna().any():
                            side_summary = kept.groupby("stance_side", as_index=False).agg(
                                contacts=("frame_index", "count"),
                                mean_swing_knee_flexion=("swing_knee_flexion_deg", "mean"),
                                mean_cue_checks=("cue_checks_passed", "mean"),
                            )
                            asym_col1, asym_col2 = st.columns(2)
                            with asym_col1:
                                st.dataframe(
                                    side_summary.rename(columns={
                                        "stance_side": "Stance side",
                                        "contacts": "Events kept",
                                        "mean_swing_knee_flexion": "Mean opposite knee flexion (°)",
                                        "mean_cue_checks": "Mean cue checks / 3",
                                    }).style.format({
                                        "Mean opposite knee flexion (°)": "{:.1f}",
                                        "Mean cue checks / 3": "{:.2f}",
                                    }),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                            with asym_col2:
                                event_chart = px.scatter(
                                    kept,
                                    x="time_s",
                                    y="swing_knee_flexion_deg",
                                    color="stance_side",
                                    symbol="cue_checks_passed",
                                    hover_data=["cue_status", "contact_proxy_score"],
                                    title="Opposite-leg knee flexion at each candidate contact",
                                    labels={
                                        "time_s": "Video time (s)",
                                        "swing_knee_flexion_deg": "Swing-knee flexion (°)",
                                        "stance_side": "Contact side",
                                        "cue_checks_passed": "Cue checks passed",
                                    },
                                )
                                event_chart.update_layout(margin=dict(l=8, r=8, t=48, b=8))
                                st.plotly_chart(event_chart, use_container_width=True)
                        st.download_button(
                            "Download contact + figure-4 review (CSV)",
                            data=report.to_csv(index=False).encode("utf-8"),
                            file_name="sprintvision_figure4_contacts.csv",
                            mime="text/csv",
                        )
                        st.markdown("**Contact snapshots**")
                        snapshot_cols = st.columns(4)
                        for idx, (_, row) in enumerate(kept.head(12).iterrows()):
                            with snapshot_cols[idx % 4]:
                                snapshot = _snapshot_with_label(
                                    skeleton_export["video_path"],
                                    float(row["time_s"]),
                                    float(st.session_state.get("sprintvision_form_review_config", {}).get("ground_line_pct", 91.0)),
                                )
                                if snapshot is not None:
                                    st.image(
                                        snapshot,
                                        caption=(
                                            f"{row['time_s']:.3f}s · {row['stance_side']} contact / "
                                            f"{row['swing_side']} swing · {row['cue_checks_passed']}/3"
                                        ),
                                        use_container_width=True,
                                    )
                    else:
                        st.info("All contact candidates are currently unchecked. Tick the events you want to keep in the first column.")
                    st.caption(
                        "Interpretation: the checker scores three configurable 2D cues on the "
                        "opposite swing leg. It does not see toes or the plantar surface, so it "
                        "cannot confirm forefoot-first contact. Camera angle, occlusion, motion "
                        "blur, and the ground-line setting can change the candidates."
                    )


run_disabled = uploaded_video is None or not worker_counts
if not worker_counts:
    st.warning("Select at least one worker count. Include 1 worker for the baseline comparison.")
elif 1 not in worker_counts:
    st.warning("The 1-worker sequential baseline is required. Add it to the selected worker counts.")
if 8 in worker_counts:
    st.warning("Eight processes load eight model copies. Start with 1, 2, and 4; use 8 only if memory remains available.")

run_clicked = st.button(
    "Run CPU processing benchmark",
    type="primary",
    disabled=run_disabled or (1 not in worker_counts),
    use_container_width=True,
)

if run_clicked and uploaded_video is not None:
    status = st.status("Preparing video and pose model…", expanded=True)
    progress_bar = st.progress(0.0)
    try:
        with tempfile.TemporaryDirectory(prefix="sprintvision_") as temp_root:
            temp_root_path = Path(temp_root)
            video_suffix = Path(uploaded_video.name).suffix or ".mp4"
            video_path = temp_root_path / f"input_video{video_suffix}"
            video_path.write_bytes(uploaded_video.getbuffer())

            status.write("1/3 · Extracting sampled frames")
            extraction = extract_video_frames(
                video_path=video_path,
                output_dir=temp_root_path / "frames",
                frame_stride=int(frame_stride),
                max_frames=int(max_frames),
            )
            progress_bar.progress(0.15)

            status.write("2/3 · Writing benchmark configuration")
            config_path = temp_root_path / "benchmark_config.json"
            output_path = temp_root_path / "benchmark_result.json"
            config_path.write_text(
                json.dumps({
                    "frame_paths": extraction["frame_paths"],
                    "model_name": DEFAULT_MODEL,
                    "imgsz": int(imgsz),
                    "confidence": float(confidence),
                    "worker_counts": worker_counts,
                    "repeats": int(repeats),
                }),
                encoding="utf-8",
            )
            progress_bar.progress(0.2)

            status.write("3/3 · Running isolated CPU benchmark process")
            runner_path = Path(__file__).with_name("benchmark_runner.py")
            command = [
                sys.executable, str(runner_path),
                "--config", str(config_path),
                "--output", str(output_path),
            ]
            # In Docker, keep the working directory on the named model-cache volume
            # so Ultralytics downloads the checkpoint somewhere persistent. Native
            # Windows runs continue to use the project directory by default.
            runner_cwd = Path(
                os.environ.get("SPRINTVISION_WORKDIR", str(Path(__file__).parent))
            )
            runner_cwd.mkdir(parents=True, exist_ok=True)
            process = subprocess.Popen(
                command,
                cwd=str(runner_cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            runner_log: list[str] = []
            assert process.stdout is not None
            for line in process.stdout:
                clean_line = line.rstrip()
                if clean_line:
                    runner_log.append(clean_line)
                    status.write(clean_line)
            return_code = process.wait()
            if return_code != 0 or not output_path.exists():
                raise RuntimeError(
                    "Benchmark runner failed. Last output:\n" + "\n".join(runner_log[-18:])
                )
            result = json.loads(output_path.read_text(encoding="utf-8"))
            progress_bar.progress(1.0)

            # Copy results into session state before TemporaryDirectory is removed.
            result["extraction"] = {
                key: value for key, value in extraction.items() if key != "frame_paths"
            }
            result["extraction"]["sampled_jpeg_bytes"] = sum(
                Path(frame_path).stat().st_size for frame_path in extraction["frame_paths"]
            )
            result["input_video_bytes"] = uploaded_video.size
            result["uploaded_filename"] = uploaded_video.name
            result["input_video_sha256"] = hashlib.sha256(uploaded_video.getbuffer()).hexdigest()
            result["fps"] = extraction["fps"]
            result["run_manifest"].update({
                "uploaded_filename": uploaded_video.name,
                "input_video_sha256": result["input_video_sha256"],
                "input_video_bytes": uploaded_video.size,
                "frame_stride": int(frame_stride),
                "maximum_sampled_frames": int(max_frames),
                "source_fps": extraction["fps"],
                "source_width": extraction["width"],
                "source_height": extraction["height"],
            })
            st.session_state["sprintvision_result"] = result

        status.update(label="Benchmark complete", state="complete", expanded=False)
    except Exception as exc:
        status.update(label="The run did not complete", state="error", expanded=True)
        st.exception(exc)
        st.stop()

result = st.session_state.get("sprintvision_result")
if result:
    st.divider()
    st.subheader("Processing benchmark")
    extraction = result["extraction"]
    metrics = pd.DataFrame(result["metrics"])
    baseline = float(result["baseline_seconds"])

    top1, top2, top3, top4 = st.columns(4)
    top1.metric("Sampled frames", f"{extraction['sampled_frames']:,}")
    top2.metric("Video frame rate", f"{result['fps']:.1f} FPS")
    top3.metric("1-worker baseline", f"{baseline:.2f} s")
    fastest = metrics.loc[metrics["median_seconds"].idxmin()]
    top4.metric("Fastest tested run", f"{fastest['workers']} worker(s)", f"{fastest['speedup']:.2f}× vs baseline")

    st.caption(
        f"Source: {result['uploaded_filename']} · "
        f"{extraction['width']}×{extraction['height']} · "
        f"sampled every {extraction['frame_stride']} frame(s) · "
        f"input size {result['imgsz']}×{result['imgsz']}"
    )
    run_monitor = (result.get("system_telemetry") or {}).get("benchmark_monitoring", {})
    if run_monitor:
        resource_cols = st.columns(3)
        resource_cols[0].metric(
            "Peak sampled RAM",
            bytes_to_gib(run_monitor.get("sampled_memory_current_max_bytes")),
        )
        if run_monitor.get("average_cpu_percent_of_quota") is not None:
            resource_cols[1].metric(
                "Average CPU / quota",
                f"{run_monitor['average_cpu_percent_of_quota']:.1f}%",
            )
            resource_cols[2].metric(
                "Peak CPU / quota",
                f"{run_monitor.get('max_cpu_percent_of_quota', 0):.1f}%",
            )
        else:
            resource_cols[1].metric("CPU telemetry", "Unavailable")
            resource_cols[2].metric("Container RAM cap", bytes_to_gib(
                (result.get("system_telemetry") or {}).get("container_memory_limit_bytes")
            ))
        st.caption("Resource samples cover the complete benchmark sweep, not an individual worker-count row.")

    display_columns = [
        "workers", "effective_workers", "median_seconds", "min_seconds",
        "max_seconds", "throughput_fps", "speedup", "parallel_efficiency_pct",
        "startup_seconds",
    ]
    if "output_frame_count" in metrics.columns:
        display_columns += ["output_frame_count", "frame_count_matches_input"]
    display_metrics = metrics[display_columns].copy()
    display_metrics = display_metrics.rename(columns={
        "workers": "Requested workers",
        "effective_workers": "Effective workers",
        "median_seconds": "Median inference (s)",
        "min_seconds": "Fastest repeat (s)",
        "max_seconds": "Slowest repeat (s)",
        "throughput_fps": "Throughput (frames/s)",
        "speedup": "Speedup (×)",
        "parallel_efficiency_pct": "Parallel efficiency (%)",
        "startup_seconds": "Startup + warm-up (s; excluded)",
        "output_frame_count": "Output frames",
        "frame_count_matches_input": "Frame count correct",
    })
    st.dataframe(
        display_metrics.style.format({
            "Median inference (s)": "{:.3f}",
            "Fastest repeat (s)": "{:.3f}",
            "Slowest repeat (s)": "{:.3f}",
            "Throughput (frames/s)": "{:.2f}",
            "Speedup (×)": "{:.2f}",
            "Parallel efficiency (%)": "{:.1f}",
            "Startup + warm-up (s; excluded)": "{:.1f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_time = px.line(
            metrics,
            x="workers",
            y="median_seconds",
            markers=True,
            title="Inference time vs CPU worker count",
            labels={"workers": "CPU worker processes", "median_seconds": "Median inference time (seconds)"},
        )
        fig_time.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig_time, use_container_width=True)
    with chart_col2:
        fig_speed = px.line(
            metrics,
            x="workers",
            y="speedup",
            markers=True,
            title="Speedup vs 1-worker baseline",
            labels={"workers": "CPU worker processes", "speedup": "Speedup (×)"},
        )
        fig_speed.add_scatter(
            x=metrics["workers"],
            y=metrics["workers"],
            mode="lines",
            name="Ideal linear speedup",
            line=dict(dash="dash"),
        )
        fig_speed.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig_speed, use_container_width=True)

    st.markdown("**How to read this:** speedup = 1-worker median time ÷ N-worker median time. Parallel efficiency = speedup ÷ effective workers × 100. Efficiency can fall as workers increase because of process overhead, memory bandwidth, and shared CPU resources.")

    selected_for_preview = st.selectbox(
        "Show annotated pose output from",
        options=sorted(result["details"].keys()),
        format_func=lambda n: f"{n} worker(s)",
    )
    details = result["details"][selected_for_preview]
    previews = details["previews"]
    if previews:
        preview_cols = st.columns(min(4, len(previews)))
        for index, preview in enumerate(previews[:4]):
            with preview_cols[index]:
                st.image(
                    base64.b64decode(preview["jpeg_b64"]),
                    caption=f"Annotated sampled frame {preview['frame_index']}",
                    use_container_width=True,
                )
    else:
        st.info("The inference completed, but no annotated preview was returned.")

    keypoint_df = pd.DataFrame(details["keypoint_rows"])
    frame_df = pd.DataFrame(details["frame_stats"])
    if not keypoint_df.empty:
        keypoint_df.insert(1, "time_s", keypoint_df["frame_index"] / float(result["fps"]))
        st.subheader("Pose coordinates")
        st.caption("The model returns 2D COCO body keypoints for detected people. Coordinates are in source-frame pixels.")
        st.dataframe(keypoint_df.head(30), use_container_width=True, hide_index=True)
        st.download_button(
            "Download keypoint coordinates (CSV)",
            data=keypoint_df.to_csv(index=False).encode("utf-8"),
            file_name="sprintvision_keypoints.csv",
            mime="text/csv",
        )
    else:
        st.warning("No person keypoints were detected in the sampled frames. Try a clearer, closer, or better-lit clip, or lower the confidence threshold.")

    if not frame_df.empty:
        frame_df["time_s"] = frame_df["frame_index"] / float(result["fps"])
        detection_fig = px.scatter(
            frame_df,
            x="time_s",
            y="detections",
            title="Detected people per sampled frame",
            labels={"time_s": "Video time (seconds)", "detections": "People detected"},
        )
        st.plotly_chart(detection_fig, use_container_width=True)

    st.download_button(
        "Download benchmark metrics (CSV)",
        data=metrics.to_csv(index=False).encode("utf-8"),
        file_name="sprintvision_benchmark.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download reproducibility manifest (JSON)",
        data=json.dumps(result.get("run_manifest", {}), indent=2).encode("utf-8"),
        file_name="sprintvision_run_manifest.json",
        mime="application/json",
    )

    with st.expander("Methodology and limitations"):
        st.markdown(
            """
            **What is timed**
            - AI pose inference on the already-extracted image frames.
            - Dispatching frame chunks to worker processes.
            - Collecting inference results from those processes.

            **What is not timed**
            - Video decoding and frame extraction.
            - Loading the model into each process.
            - One warm-up inference per process.

            **Parallel design**
            - One independent YOLO model instance per process.
            - CPU-only execution; each worker is restricted to one PyTorch intra-op thread.
            - Frames are split into balanced contiguous chunks.
            - The 1-worker run is the sequential baseline.

            **Athletics interpretation**
            - The model estimates 17 2D COCO body keypoints; it does not directly measure sprint velocity,
              ground-contact time, force, or validated joint angles.
            - Pixel coordinates are not physical distances. Camera calibration and a suitable camera view
              would be required for defensible spatial measurements.
            - Use the overlay and coordinate export as material for athlete-led inspection, not as a
              substitute for a validated biomechanics system.
            """
        )

st.divider()
st.caption(
    "Sprint Lab · Student research prototype · CPU performance study · "
    "2D pose and contact checks are visual estimates, not validated biomechanics measurements."
)


# -----------------------------------------------------------------------------
# Integrated HPC system-design and operations view (six-step course outcome).
# -----------------------------------------------------------------------------
runtime_snapshot = get_runtime_telemetry()
benchmark_result = st.session_state.get("sprintvision_result")

st.divider()
st.markdown("### Integrated HPC system design")
st.caption("The application is a single-node CPU-parallel prototype. This section maps its workload, resource choices, architecture, software, benchmark evidence and operating procedure to the six-step HPC design process.")

rt = runtime_snapshot
monitoring = (benchmark_result or {}).get("system_telemetry", {}).get("benchmark_monitoring", {})
metric_cols = st.columns(4)
metric_cols[0].metric("CPU quota", f"{rt['container_cpu_quota_cores']:.1f} cores" if rt.get("container_cpu_quota_cores") else "Not reported")
metric_cols[1].metric("Container RAM limit", bytes_to_gib(rt.get("container_memory_limit_bytes")))
metric_cols[2].metric("Current container RAM", bytes_to_gib(rt.get("container_memory_current_bytes")))
metric_cols[3].metric("Peak benchmark RAM", bytes_to_gib(monitoring.get("sampled_memory_current_max_bytes")))
if monitoring.get("average_cpu_percent_of_quota") is not None:
    cpu_cols = st.columns(2)
    cpu_cols[0].metric("Average CPU / quota", f"{monitoring['average_cpu_percent_of_quota']:.1f}%")
    cpu_cols[1].metric("Max CPU / quota", f"{monitoring['max_cpu_percent_of_quota']:.1f}%")
else:
    st.caption("Cgroup CPU telemetry is unavailable in this runtime. Use `docker stats sprintvision-hpc` for live CPU and memory monitoring.")

step_tabs = st.tabs(["1 · Characterize", "2 · Requirements", "3 · Architecture", "4 · Program", "5 · Measure", "6 · Operate"])
with step_tabs[0]:
    st.markdown("**Workload:** AI pose estimation on independent sampled sprint-video frames.")
    st.markdown("- Computational pattern: repeated neural-network inference; expected to be compute-heavy, but actual CPU utilization must be measured.\n- Parallelism: data parallel; frames are distributed in balanced chunks to independent processes.\n- Memory: each process loads its own model copy, so memory use can rise with worker count.\n- Data access: sequential video decode, JPEG frame files, parallel frame reads, result aggregation.\n- Communication: low worker-to-worker communication; workers return keypoint tables.")
    if benchmark_result:
        ex = benchmark_result.get("extraction", {})
        cols = st.columns(4)
        cols[0].metric("Video size", f"{benchmark_result.get('input_video_bytes', 0)/(1024**2):.1f} MiB")
        cols[1].metric("Sampled frames", str(ex.get("sampled_frames", "—")))
        cols[2].metric("Resolution", f"{ex.get('width','—')}×{ex.get('height','—')}")
        cols[3].metric("Sampled JPEG data", f"{ex.get('sampled_jpeg_bytes',0)/(1024**2):.1f} MiB")
    else:
        st.info("Upload a clip and run the benchmark to populate video size, frame count, resolution and sampled-data volume.")
with step_tabs[1]:
    st.markdown("**Current resource policy**")
    st.markdown("- Container budget: 8 CPU cores, 12 GiB RAM, 256 process IDs (configurable in `compose.yaml`).\n- Experiment: 1, 2 and 4 worker processes; 8 workers only as an optional stress test.\n- GPU: not required for the CPU-only comparison; GPU inference is a separate future experiment.\n- Storage: source video, sampled frames, persistent model cache, temporary rendered frames and exported MP4/CSV.\n- Network: no inter-worker networking; initial model download needs internet unless weights are already cached.\n- Correctness: same sampled inputs and model settings across worker counts; check frame count and keypoint output consistency.")
    st.warning("RAM per worker is deliberately measured rather than guessed: each worker loads a separate model instance. Select the highest worker count that stays within the memory budget.")
with step_tabs[2]:
    st.markdown("**Selected architecture: single-node shared-memory CPU parallelism.**")
    st.code("Sprint video → OpenCV frame extraction → ProcessPoolExecutor → YOLO pose model per worker → keypoint aggregation → dashboard / CSV / skeleton MP4", language="text")
    st.markdown("A distributed cluster is not justified for the current course-scale input: the frame tasks have low communication demand and can be processed within one machine. A GPU or hybrid architecture is a future controlled comparison, not part of the current CPU benchmark.")
with step_tabs[3]:
    st.markdown("- **Parallel model:** Python `ProcessPoolExecutor` using the `spawn` start method.\n- **AI runtime:** Ultralytics YOLO26n-Pose with PyTorch CPU inference.\n- **Thread policy:** one PyTorch intra-op thread per worker to limit oversubscription.\n- **Video/data:** OpenCV and pandas.\n- **Interface:** Streamlit and Plotly.\n- **Deployment:** Docker Compose; Python 3.11 image; CPU-only PyTorch wheels.")
    st.caption(f"Runtime: Python {rt.get('python','—')} · {rt.get('platform','—')} · cgroup source: {rt.get('cgroup_source') or 'not detected'}")
with step_tabs[4]:
    st.markdown("**Benchmark method**")
    st.markdown("- Baseline: 1 worker. Compare 2 and 4 workers; optional 8-worker stress test.\n- Hold constant: input frames, model, resolution, confidence threshold and repeat count.\n- Report median inference time, throughput, speedup and parallel efficiency.\n- Timed: task dispatch + inference + result collection. Excluded: video decoding, model loading, warm-up and preview rendering.")
    if benchmark_result:
        st.success("A benchmark result is loaded. Use the table above and download the benchmark CSV; the resource sample below belongs to this run.")
        manifest = benchmark_result.get("run_manifest", {})
        st.json(manifest)
    else:
        st.info("No benchmark has been run in this session. Do not present speedup or efficiency numbers until you have run the experiment on the target machine.")
with step_tabs[5]:
    st.markdown("**Operational controls**")
    st.markdown("- Health check: Streamlit health endpoint.\n- Restart policy: `unless-stopped`.\n- Model cache: named Docker volume `sprintvision-hpc-models`.\n- Resource controls: CPU quota, memory limit and PID limit.\n- Bind address: localhost only (`127.0.0.1:8510`).\n- Monitor: `docker stats sprintvision-hpc`.\n- Logs: `docker compose logs -f sprintvision`.\n- Stop safely: `docker compose down` (do not use `-v` unless you intend to delete the model cache).")
    st.code("docker compose up -d --build\ndocker compose ps\ndocker stats sprintvision-hpc\ndocker compose logs -f sprintvision\ndocker compose down", language="powershell")

report_text = build_hpc_report_markdown(runtime_snapshot, benchmark_result)
st.download_button(
    "Download six-step HPC system design report (Markdown)",
    data=report_text.encode("utf-8"),
    file_name="SprintVision_HPC_System_Design_Report.md",
    mime="text/markdown",
)
