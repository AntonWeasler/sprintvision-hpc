"""Side-view sprint contact and figure-4 cue review using 2D pose landmarks.

This is an athlete-facing review aid, not a validated biomechanics instrument.
The COCO pose model has ankle keypoints but no toe/forefoot landmarks, so the
contact detector returns ankle/ground-line *candidates*, never confirmed
forefoot contacts.
"""
from __future__ import annotations

from math import acos, degrees, hypot
from typing import Any

# COCO-17 indices returned by the selected YOLO pose model.
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16


def _point(points: list[list[float]], index: int, min_conf: float = 0.20):
    if index >= len(points) or len(points[index]) < 2:
        return None
    p = points[index]
    x, y = float(p[0]), float(p[1])
    conf = float(p[2]) if len(p) > 2 else 1.0
    if conf < min_conf:
        return None
    return (x, y, conf)


def _joint_angle(a, b, c) -> float | None:
    """Return the interior angle ABC in degrees (straight ~= 180°)."""
    if a is None or b is None or c is None:
        return None
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    denom = hypot(bax, bay) * hypot(bcx, bcy)
    if denom <= 1e-8:
        return None
    cosine = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / denom))
    return degrees(acos(cosine))


def _torso_scale(points: list[list[float]], fallback: float) -> float:
    ls = _point(points, LEFT_SHOULDER)
    rs = _point(points, RIGHT_SHOULDER)
    lh = _point(points, LEFT_HIP)
    rh = _point(points, RIGHT_HIP)
    if ls and rs and lh and rh:
        shoulder_mid = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
        hip_mid = ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2)
        length = hypot(shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1])
        if length > 1:
            return length
    return max(1.0, fallback * 0.20)


def _swing_leg_metrics(
    points: list[list[float]],
    swing_side: str,
    run_direction: str,
    image_height: int,
    knee_flexion_min: float,
    knee_flexion_max: float,
    min_forward_ratio: float,
    min_tuck_ratio: float,
) -> dict[str, Any]:
    if swing_side == "left":
        hip_i, knee_i, ankle_i = LEFT_HIP, LEFT_KNEE, LEFT_ANKLE
    else:
        hip_i, knee_i, ankle_i = RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE
    hip = _point(points, hip_i)
    knee = _point(points, knee_i)
    ankle = _point(points, ankle_i)
    scale = _torso_scale(points, image_height)
    direction_sign = 1.0 if run_direction == "Left to right" else -1.0

    angle = _joint_angle(hip, knee, ankle)
    knee_flexion = None if angle is None else 180.0 - angle
    forward_ratio = None
    tuck_ratio = None
    knee_lift_ratio = None
    if hip and knee:
        forward_ratio = direction_sign * (knee[0] - hip[0]) / scale
        knee_lift_ratio = (hip[1] - knee[1]) / scale
    if knee and ankle:
        tuck_ratio = direction_sign * (knee[0] - ankle[0]) / scale

    flex_ok = (
        knee_flexion is not None
        and knee_flexion_min <= knee_flexion <= knee_flexion_max
    )
    front_ok = forward_ratio is not None and forward_ratio >= min_forward_ratio
    tuck_ok = tuck_ratio is not None and tuck_ratio >= min_tuck_ratio
    checks = [flex_ok, front_ok, tuck_ok]
    passed = sum(bool(v) for v in checks)
    status = "3/3 · matches configured cue" if passed == 3 else (
        "2/3 · review this rep" if passed == 2 else "1/3 or less · review this rep"
    )

    return {
        "swing_side": swing_side,
        "swing_knee_flexion_deg": None if knee_flexion is None else round(knee_flexion, 1),
        "knee_forward_torso_ratio": None if forward_ratio is None else round(forward_ratio, 3),
        "ankle_tucked_torso_ratio": None if tuck_ratio is None else round(tuck_ratio, 3),
        "knee_lift_torso_ratio": None if knee_lift_ratio is None else round(knee_lift_ratio, 3),
        "check_knee_bend": bool(flex_ok),
        "check_front_side_knee": bool(front_ok),
        "check_ankle_fold": bool(tuck_ok),
        "cue_checks_passed": int(passed),
        "cue_status": status,
    }


def analyze_figure4_contacts(
    pose_frames: list[dict[str, Any]],
    fps: float,
    image_width: int,
    image_height: int,
    ground_line_pct: float = 91.0,
    contact_band_pct: float = 10.0,
    max_vertical_speed_h_per_s: float = 1.5,
    run_direction: str = "Left to right",
    knee_flexion_min: float = 50.0,
    knee_flexion_max: float = 135.0,
    min_forward_ratio: float = 0.0,
    min_tuck_ratio: float = 0.0,
    min_event_gap_seconds: float = 0.12,
) -> list[dict[str, Any]]:
    """Find possible ankle-ground contacts and inspect the opposite swing leg.

    Contact is estimated from ankle proximity to a user-calibrated ground line
    plus low vertical ankle movement. The detector cannot identify the forefoot
    itself because COCO-17 contains ankle centres, not toe/heel landmarks.
    """
    if not pose_frames:
        return []
    fps = max(1.0, float(fps or 30.0))
    width = max(1, int(image_width))
    height = max(1, int(image_height))
    ground_y = height * max(0.0, min(100.0, ground_line_pct)) / 100.0
    band_h = height * max(1.0, min(30.0, contact_band_pct)) / 100.0
    max_vy = max(0.05, float(max_vertical_speed_h_per_s)) * height

    ordered = sorted(pose_frames, key=lambda x: int(x.get("frame_index", 0)))
    by_frame: dict[int, list[list[float]]] = {}
    for item in ordered:
        raw_points = item.get("keypoints") or []
        if raw_points:
            by_frame[int(item.get("frame_index", 0))] = raw_points

    frame_indices = sorted(by_frame)
    if not frame_indices:
        return []
    # Use actual frame-number differences, so skipped/failed pose frames do not
    # masquerade as adjacent video frames.
    points_by_frame = by_frame
    contact_states: dict[tuple[int, str], bool] = {}
    for side, ankle_i in (("left", LEFT_ANKLE), ("right", RIGHT_ANKLE)):
        for position, frame_idx in enumerate(frame_indices):
            points = points_by_frame[frame_idx]
            ankle = _point(points, ankle_i)
            if ankle is None:
                contact_states[(frame_idx, side)] = False
                continue
            prev_idx = frame_indices[position - 1] if position > 0 else None
            next_idx = frame_indices[position + 1] if position + 1 < len(frame_indices) else None
            if prev_idx is not None and next_idx is not None:
                prev_p = _point(points_by_frame[prev_idx], ankle_i)
                next_p = _point(points_by_frame[next_idx], ankle_i)
                elapsed = (next_idx - prev_idx) / fps
                vy = (next_p[1] - prev_p[1]) / elapsed if prev_p and next_p and elapsed > 0 else float("inf")
            elif prev_idx is not None:
                prev_p = _point(points_by_frame[prev_idx], ankle_i)
                elapsed = (frame_idx - prev_idx) / fps
                vy = (ankle[1] - prev_p[1]) / elapsed if prev_p and elapsed > 0 else float("inf")
            else:
                vy = 0.0
            close_to_ground = (ground_y - band_h) <= ankle[1] <= (ground_y + height * 0.02)
            stable_vertically = abs(vy) <= max_vy
            contact_states[(frame_idx, side)] = bool(close_to_ground and stable_vertically)

    events: list[dict[str, Any]] = []
    last_event_time = {"left": -1e9, "right": -1e9}
    for position, frame_idx in enumerate(frame_indices):
        points = points_by_frame[frame_idx]
        for stance_side in ("left", "right"):
            current = contact_states.get((frame_idx, stance_side), False)
            previous_idx = frame_indices[position - 1] if position > 0 else None
            previous = contact_states.get((previous_idx, stance_side), False) if previous_idx is not None else False
            time_s = frame_idx / fps
            # Rising edge of a low/stable ankle window, with a refractory gap.
            if not current or previous or (time_s - last_event_time[stance_side] < min_event_gap_seconds):
                continue
            ankle_i = LEFT_ANKLE if stance_side == "left" else RIGHT_ANKLE
            ankle = _point(points, ankle_i)
            if ankle is None:
                continue
            prev_idx = frame_indices[position - 1] if position > 0 else None
            next_idx = frame_indices[position + 1] if position + 1 < len(frame_indices) else None
            vertical_velocity = 0.0
            if prev_idx is not None and next_idx is not None:
                prev_p = _point(points_by_frame[prev_idx], ankle_i)
                next_p = _point(points_by_frame[next_idx], ankle_i)
                elapsed = (next_idx - prev_idx) / fps
                if prev_p and next_p and elapsed > 0:
                    vertical_velocity = (next_p[1] - prev_p[1]) / elapsed
            proximity = max(0.0, min(1.0, 1.0 - abs(ground_y - ankle[1]) / max(1.0, band_h)))
            stability = max(0.0, min(1.0, 1.0 - abs(vertical_velocity) / max(1.0, max_vy)))
            contact_conf = min(ankle[2], (0.65 * proximity + 0.35 * stability))
            swing_side = "right" if stance_side == "left" else "left"
            swing = _swing_leg_metrics(
                points, swing_side, run_direction, height,
                knee_flexion_min, knee_flexion_max,
                min_forward_ratio, min_tuck_ratio,
            )
            events.append({
                "include": True,
                "time_s": round(time_s, 3),
                "frame_index": frame_idx,
                "stance_side": stance_side,
                "contact_proxy_score": round(contact_conf, 2),
                "contact_note": "possible ankle-ground contact; forefoot not directly visible to COCO-17",
                **swing,
            })
            last_event_time[stance_side] = time_s
    return events


def add_manual_contact_events(
    pose_frames: list[dict[str, Any]],
    manual_times: list[float],
    stance_side: str,
    fps: float,
    image_height: int,
    run_direction: str,
    knee_flexion_min: float = 50.0,
    knee_flexion_max: float = 135.0,
    min_forward_ratio: float = 0.0,
    min_tuck_ratio: float = 0.0,
) -> list[dict[str, Any]]:
    """Evaluate athlete-marked touchdown times when ankle proxy misses a strike."""
    if stance_side not in {"left", "right"}:
        raise ValueError("stance_side must be 'left' or 'right'.")
    fps = max(1.0, float(fps or 30.0))
    by_frame = {
        int(item.get("frame_index", 0)): item.get("keypoints") or []
        for item in pose_frames
        if item.get("keypoints")
    }
    if not by_frame:
        return []
    available = sorted(by_frame)
    events: list[dict[str, Any]] = []
    swing_side = "right" if stance_side == "left" else "left"
    max_time = max(available) / fps
    for requested_time in manual_times:
        requested_time = float(requested_time)
        if requested_time < 0 or requested_time > max_time:
            raise ValueError(
                f"Manual {stance_side}-foot time {requested_time:.3f}s is outside the "
                f"available clip segment (0.000–{max_time:.3f}s)."
            )
        frame_idx = int(round(requested_time * fps))
        nearest = min(available, key=lambda idx: abs(idx - frame_idx))
        points = by_frame[nearest]
        swing = _swing_leg_metrics(
            points, swing_side, run_direction, image_height,
            knee_flexion_min, knee_flexion_max,
            min_forward_ratio, min_tuck_ratio,
        )
        events.append({
            "include": True,
            "time_s": round(nearest / fps, 3),
            "frame_index": nearest,
            "stance_side": stance_side,
            "contact_proxy_score": None,
            "contact_note": "manual touchdown marker supplied by athlete",
            **swing,
        })
    return events
