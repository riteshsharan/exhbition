"""Phase 6: Replay script for tuning thresholds over a folder of recorded clips.

Usage:
    python replay_clips.py --clips-dir session_outputs --ball-x 320 --ball-y 260
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2

from ball_tracker import create_ball_seed
from config import AnalyserConfig
from video_processor import analyse_penalty_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay recorded clips and print scores + fault flags.")
    parser.add_argument("--clips-dir", type=Path, default=Path("session_outputs"), help="Folder of .mp4 clips")
    parser.add_argument("--ball-x", type=float, required=True, help="Ball X coordinate in clip pixels")
    parser.add_argument("--ball-y", type=float, required=True, help="Ball Y coordinate in clip pixels")
    parser.add_argument("--ball-radius", type=float, default=0.0, help="Optional ball radius override (px)")
    args = parser.parse_args()

    clips: List[Path] = sorted(args.clips_dir.glob("*.mp4"))
    if not clips:
        print(f"No .mp4 clips found in {args.clips_dir}")
        return 1

    cfg = AnalyserConfig(save_annotated_snapshots=False)
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        ok, first_frame = cap.read()
        cap.release()
        if not ok or first_frame is None:
            print(f"[SKIP] {clip.name}: unreadable")
            continue

        seed, seed_msg = create_ball_seed(first_frame, (args.ball_x, args.ball_y), radius_override=args.ball_radius)
        if seed is None:
            print(f"[SKIP] {clip.name}: ball seed failed ({seed_msg})")
            continue

        ts_path = clip.with_name(f"{clip.stem}_timestamps.json")
        try:
            rep = analyse_penalty_video(
                video_path=clip,
                config=cfg,
                ball_seed=seed,
                timestamps_path=ts_path if ts_path.exists() else None,
                log_faults=False,
            )
            gate = rep.validity_gate
            faults = gate.fault_codes if gate is not None else []
            sc = rep.scorecard
            print(
                f"{clip.name} | fps={rep.video_fps:.1f} | flight={rep.ball_summary.in_flight_frames} | "
                f"pose={rep.pose_summary.detected_frames} | mode={sc.score_mode} | "
                f"overall={sc.overall_score} power={sc.power_score} | faults={faults}"
            )
        except Exception as exc:
            print(f"[ERR] {clip.name}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
