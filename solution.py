"""
solution.py
Sentio Mind · Project 2 · Smart Behavioral Video Compression

Run: python solution.py
Requires ffmpeg installed and available on PATH.
"""

import base64
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    pass

try:
    from imageio_ffmpeg import get_ffmpeg_exe
except ImportError:
    pass

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
# Try to auto-detect input video (supports .mov, .mp4, .avi)
_inputs = [Path("video_sample_1.mov"), Path("video_sample_1.mp4"), Path("video_sample_1.avi")]
VIDEO_IN = next((p for p in _inputs if p.exists()), Path("video_sample_1.mov"))
VIDEO_OUT = Path("compressed_output.mp4")
REPORT_HTML_OUT = Path("compression_report.html")
SEGMENTS_JSON_OUT = Path("segments_kept.json")

PHASH_THRESHOLD = 0.95   # similarity above this = near-duplicate, discard
MOTION_KEEP_THRESH = 0.15   # keep frame if motion exceeds this (no face needed)
MOTION_DISCARD_THRESH = 0.05   # definitely discard below this
CONTEXT_EVERY_SEC = 3      # force-keep one frame every this many seconds
OUTPUT_FPS = 12     # frame rate of the output video
OUTPUT_CRF = 28     # ffmpeg quality: lower = better quality + larger file

# Runtime thresholds default to configured constants and can be auto-calibrated.
MOTION_KEEP_THRESH_RUNTIME = MOTION_KEEP_THRESH
MOTION_DISCARD_THRESH_RUNTIME = MOTION_DISCARD_THRESH

# Performance knobs for faster processing on laptop CPUs.
FLOW_MAX_WIDTH = 320
FACE_MAX_WIDTH = 360
FACE_CACHE_SIMILARITY = 0.985
CALIBRATION_MAX_SAMPLES = 240

# Cache to avoid re-converting previous frame to grayscale in each loop.
_LAST_FRAME_GRAY = None
_LAST_FRAME_HASH = ""
_LAST_FACE_FOUND = False


# ---------------------------------------------------------------------------
# PERCEPTUAL HASH
# ---------------------------------------------------------------------------

def compute_phash(frame: np.ndarray) -> str:
    """
    Compute a 64-bit perceptual hash from a frame.
    Steps: grayscale -> 32x32 resize -> DCT -> top-left 8x8 -> mean threshold.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low_freq = dct[:8, :8]
    mean_val = float(np.mean(low_freq))
    bits = (low_freq >= mean_val).astype(np.uint8).flatten()
    return "".join("1" if b else "0" for b in bits)


def phash_similarity(h1: str, h2: str) -> float:
    """
    Return similarity between two hash strings using normalized Hamming distance.
    """
    if not h1 or not h2 or len(h1) != len(h2):
        return 0.0

    hamming_distance = sum(c1 != c2 for c1, c2 in zip(h1, h2))
    return 1.0 - (hamming_distance / len(h1))


# ---------------------------------------------------------------------------
# MOTION SCORE
# ---------------------------------------------------------------------------

def compute_motion_score(prev_gray, curr_gray: np.ndarray) -> float:
    """
    Dense optical flow between two grayscale frames. Return bounded mean magnitude.
    """
    if prev_gray is None:
        return 0.0

    # Run optical flow on downscaled grayscale frames for speed.
    ph, pw = prev_gray.shape[:2]
    if pw > FLOW_MAX_WIDTH:
        scale = FLOW_MAX_WIDTH / float(pw)
        new_size = (FLOW_MAX_WIDTH, max(1, int(ph * scale)))
        prev_proc = cv2.resize(prev_gray, new_size, interpolation=cv2.INTER_AREA)
        curr_proc = cv2.resize(curr_gray, new_size, interpolation=cv2.INTER_AREA)
    else:
        prev_proc = prev_gray
        curr_proc = curr_gray

    flow = cv2.calcOpticalFlowFarneback(
        prev_proc,
        curr_proc,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(min(np.mean(mag), 1.0))


def has_face_gray(gray: np.ndarray, cascade) -> bool:
    """
    Face detection using grayscale input; downscale for speed while keeping recall.
    """
    gh, gw = gray.shape[:2]
    if gw > FACE_MAX_WIDTH:
        scale = FACE_MAX_WIDTH / float(gw)
        detect_size = (FACE_MAX_WIDTH, max(1, int(gh * scale)))
        gray_proc = cv2.resize(gray, detect_size, interpolation=cv2.INTER_AREA)
        min_face = (max(12, int(20 * scale)), max(12, int(20 * scale)))
    else:
        gray_proc = gray
        min_face = (20, 20)

    gray_eq = cv2.equalizeHist(gray_proc)
    faces = cascade.detectMultiScale(
        gray_eq,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=min_face,
    )
    return len(faces) > 0


def auto_calibrate_motion_thresholds(cap, fps_in: float, duration_sec: float) -> tuple:
    """
    Derive robust motion thresholds from the first 30 seconds of video.
    Returns: (keep_thresh, discard_thresh, sample_count)
    """
    if cap is None or fps_in <= 0:
        return MOTION_KEEP_THRESH, MOTION_DISCARD_THRESH, 0

    calib_seconds = min(30.0, max(duration_sec, 0.0))
    calib_frames = int(calib_seconds * fps_in)
    if calib_frames < 2:
        return MOTION_KEEP_THRESH, MOTION_DISCARD_THRESH, 0

    original_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
    motions = []

    # Sample sparse points across first 30 seconds to avoid long calibration time.
    sample_count = int(min(CALIBRATION_MAX_SAMPLES, max(2, calib_frames // 4)))
    sample_positions = np.linspace(0, calib_frames - 1, num=sample_count, dtype=np.int32)

    prev_gray = None
    for pos in sample_positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
        ret, frame = cap.read()
        if not ret:
            continue

        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            motions.append(compute_motion_score(prev_gray, curr_gray))
        prev_gray = curr_gray

    cap.set(cv2.CAP_PROP_POS_FRAMES, original_pos)

    if not motions:
        return MOTION_KEEP_THRESH, MOTION_DISCARD_THRESH, 0

    p20 = float(np.percentile(motions, 20))
    p70 = float(np.percentile(motions, 70))

    # Keep thresholds bounded so calibration cannot produce pathological values.
    discard_thresh = max(0.01, min(0.40, p20))
    keep_thresh = max(discard_thresh + 0.02, min(0.90, p70))
    return keep_thresh, discard_thresh, len(motions)


# ---------------------------------------------------------------------------
# FACE PRESENCE CHECK
# ---------------------------------------------------------------------------

def has_face(frame: np.ndarray, cascade) -> bool:
    """
    True if at least one face detected with histogram equalization applied.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return has_face_gray(gray, cascade)


# ---------------------------------------------------------------------------
# FRAME KEEP DECISION
# ---------------------------------------------------------------------------

def should_keep_frame(frame: np.ndarray,
                      prev_frame,
                      prev_kept_hash: str,
                      last_kept_time_sec: float,
                      current_time_sec: float,
                      cascade) -> tuple:
    """
    Apply the 5-step decision algorithm.
    Return: (keep: bool, reason: str, motion_score: float, face_found: bool)
    """
    global MOTION_KEEP_THRESH_RUNTIME, MOTION_DISCARD_THRESH_RUNTIME
    global _LAST_FRAME_GRAY, _LAST_FRAME_HASH, _LAST_FACE_FOUND

    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def finish(keep: bool, reason: str, motion: float, face: bool) -> tuple:
        global _LAST_FRAME_GRAY, _LAST_FRAME_HASH, _LAST_FACE_FOUND
        _LAST_FRAME_GRAY = curr_gray
        _LAST_FRAME_HASH = curr_hash
        _LAST_FACE_FOUND = face
        return keep, reason, motion, face

    # Step 1: pHash similarity against last kept frame.
    curr_hash = compute_phash(frame)
    is_duplicate = False
    if prev_kept_hash:
        similarity = phash_similarity(curr_hash, prev_kept_hash)
        if similarity > PHASH_THRESHOLD:
            is_duplicate = True

    # Step 2: motion score against previous frame.
    prev_gray = None
    if prev_frame is not None:
        prev_gray = _LAST_FRAME_GRAY if _LAST_FRAME_GRAY is not None else cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    motion_score = compute_motion_score(prev_gray, curr_gray)
    low_motion_candidate = motion_score < MOTION_DISCARD_THRESH_RUNTIME

    # Step 3: face override keeps frame regardless of step 1/2 outcomes.
    face_found = False
    if _LAST_FRAME_HASH:
        adjacent_sim = phash_similarity(curr_hash, _LAST_FRAME_HASH)
        if adjacent_sim >= FACE_CACHE_SIMILARITY:
            face_found = _LAST_FACE_FOUND
        else:
            face_found = has_face_gray(curr_gray, cascade)
    else:
        face_found = has_face_gray(curr_gray, cascade)
    high_motion = motion_score > MOTION_KEEP_THRESH_RUNTIME

    if face_found:
        if high_motion:
            return finish(True, "face_and_motion", motion_score, True)
        return finish(True, "face_detected", motion_score, True)

    # Step 4: motion override when no face is found.
    if high_motion:
        return finish(True, "motion_above_threshold", motion_score, False)

    # Step 5: periodic context frame override.
    if (current_time_sec - last_kept_time_sec) >= CONTEXT_EVERY_SEC:
        return finish(True, "context_frame", motion_score, False)

    if is_duplicate:
        return finish(False, "discarded_duplicate", motion_score, False)

    if low_motion_candidate:
        return finish(False, "discarded_static", motion_score, False)

    return finish(False, "discarded_static", motion_score, False)


# ---------------------------------------------------------------------------
# THUMBNAIL HELPER
# ---------------------------------------------------------------------------

def frame_to_b64_thumb(frame: np.ndarray, width: int = 200) -> str:
    """Resize frame keeping aspect ratio, encode as base64 JPEG."""
    h, w = frame.shape[:2]
    nh = int(h * width / w)
    thumb = cv2.resize(frame, (width, nh), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return base64.b64encode(buf).decode("utf-8")


def resolve_ffmpeg_executable() -> str:
    """
    Resolve an ffmpeg executable from PATH, common Windows locations,
    or imageio-ffmpeg fallback.
    """
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    # Common Windows installs.
    candidate_roots = [
        os.environ.get("ProgramFiles", ""),
        os.environ.get("ProgramFiles(x86)", ""),
        str(Path.home() / "scoop" / "apps"),
    ]
    candidates = [
        Path(root) / "ffmpeg" / "bin" / "ffmpeg.exe"
        for root in candidate_roots
        if root
    ]
    candidates.append(Path.home() / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe")

    for cand in candidates:
        if cand.exists():
            return str(cand)

    # Python package fallback: pip install imageio-ffmpeg
    try:
        ffmpeg_exe = get_ffmpeg_exe()
        if ffmpeg_exe and Path(ffmpeg_exe).exists():
            return ffmpeg_exe
    except Exception:
        pass

    raise RuntimeError(
        "ffmpeg not found. Install ffmpeg on PATH or install imageio-ffmpeg in this venv."
    )


# ---------------------------------------------------------------------------
# VIDEO WRITING
# ---------------------------------------------------------------------------

def write_frames_to_video(kept_frames: list, output_path: Path,
                          fps: float, frame_size: tuple):
    """
    Write kept frames to temp AVI, then re-encode to H.264 MP4 with ffmpeg.
    """
    if fps <= 0:
        raise ValueError("Output FPS must be positive")

    temp_avi = output_path.with_name("temp_raw.avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(temp_avi), fourcc, float(fps), frame_size)

    if not writer.isOpened():
        raise RuntimeError("Failed to create temporary video writer")

    try:
        if not kept_frames:
            blank = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
            writer.write(blank)
        else:
            for frame in kept_frames:
                if frame.shape[1] != frame_size[0] or frame.shape[0] != frame_size[1]:
                    frame = cv2.resize(frame, frame_size, interpolation=cv2.INTER_AREA)
                writer.write(frame)
    finally:
        writer.release()

    ffmpeg_exe = resolve_ffmpeg_executable()
    ffmpeg_cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(temp_avi),
        "-r",
        str(int(fps)),
        "-vcodec",
        "libx264",
        "-crf",
        str(OUTPUT_CRF),
        "-preset",
        "fast",
        str(output_path),
    ]

    try:
        proc = subprocess.run(ffmpeg_cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg executable was not found.") from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() if exc.stderr else "Unknown ffmpeg error"
        raise RuntimeError(f"ffmpeg encode failed: {stderr}") from exc
    finally:
        if temp_avi.exists():
            temp_avi.unlink()

    if proc.returncode != 0:
        raise RuntimeError("ffmpeg finished with a non-zero exit code")


# ---------------------------------------------------------------------------
# HTML REPORT
# ---------------------------------------------------------------------------

def generate_compression_report(segments: list, stats: dict, output_path: Path):
    """
    Create an offline HTML report with metrics and storyboard thumbnails.
    """
    reduction = stats.get("reduction_pct", 0.0)
    orig_size = stats.get("original_size_mb", 0.0)
    comp_size = stats.get("compressed_size_mb", 0.0)
    orig_dur = stats.get("original_duration_sec", 0.0)
    comp_dur = stats.get("compressed_duration_sec", 0.0)
    proc_time = stats.get("processing_time_sec", 0.0)
    kept = stats.get("frames_kept", 0)
    total = stats.get("frames_original", 0)
    discarded = max(total - kept, 0)

    cards = []
    for seg in segments:
        thumb = seg.get("thumbnail_b64", "")
        cards.append(
            """
            <article class=\"card\">
              <img alt=\"segment thumbnail\" src=\"data:image/jpeg;base64,{thumb}\" />
              <div class=\"meta\">
                <div><strong>Segment #{sid}</strong></div>
                <div>{start:.2f}s - {end:.2f}s</div>
                <div>Reason: {reason}</div>
                <div>Frames: {frames}</div>
                <div>Avg motion: {motion:.3f}</div>
                <div>Face count: {faces}</div>
              </div>
            </article>
            """.format(
                thumb=thumb,
                sid=seg.get("segment_id", 0),
                start=seg.get("start_sec", 0.0),
                end=seg.get("end_sec", 0.0),
                reason=seg.get("reason_kept", "unknown"),
                frames=seg.get("frames_in_segment", 0),
                motion=seg.get("motion_score_avg", 0.0),
                faces=seg.get("face_count_in_segment", 0),
            )
        )

    if not cards:
        cards_html = "<p>No segments kept. Check thresholds and input video.</p>"
    else:
        cards_html = "\n".join(cards)

    html = f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Compression Report</title>
  <style>
    :root {{
      --bg: #f7f5ef;
      --fg: #1f1c17;
      --card: #ffffff;
      --accent: #b35c1e;
      --muted: #736a5d;
      --border: #ddd3c5;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Tahoma, sans-serif;
      color: var(--fg);
      background: radial-gradient(circle at 20% 20%, #fff7e8, var(--bg));
      line-height: 1.4;
    }}
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 24px; }}
    h1 {{ margin: 0 0 8px 0; font-size: 30px; }}
    .sub {{ color: var(--muted); margin-bottom: 20px; }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .stat {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
    }}
    .k {{ color: var(--muted); font-size: 13px; }}
    .v {{ font-size: 24px; font-weight: 700; }}
    .good {{ color: #1f7a34; }}
    .warn {{ color: #a2461a; }}
    h2 {{ margin: 24px 0 12px 0; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
      gap: 14px;
    }}
    .card {{
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      background: var(--card);
    }}
    .card img {{ width: 100%; display: block; }}
    .meta {{ padding: 10px; font-size: 13px; color: var(--muted); }}
    .foot {{ margin-top: 18px; font-size: 12px; color: var(--muted); }}
  </style>
</head>
<body>
  <div class=\"wrap\">
    <h1>Smart Behavioral Video Compression Report</h1>
    <div class=\"sub\">Generated by solution.py · Offline report</div>

    <section class=\"stats\">
      <div class=\"stat\"><div class=\"k\">Original Size (MB)</div><div class=\"v\">{orig_size:.2f}</div></div>
      <div class=\"stat\"><div class=\"k\">Compressed Size (MB)</div><div class=\"v\">{comp_size:.2f}</div></div>
      <div class=\"stat\"><div class=\"k\">Reduction</div><div class=\"v {'good' if reduction >= 70 else 'warn'}\">{reduction:.1f}%</div></div>
      <div class=\"stat\"><div class=\"k\">Original Duration (s)</div><div class=\"v\">{orig_dur:.2f}</div></div>
      <div class=\"stat\"><div class=\"k\">Compressed Duration (s)</div><div class=\"v\">{comp_dur:.2f}</div></div>
      <div class=\"stat\"><div class=\"k\">Processing Time (s)</div><div class=\"v\">{proc_time:.2f}</div></div>
      <div class=\"stat\"><div class=\"k\">Frames Kept</div><div class=\"v\">{kept}</div></div>
      <div class=\"stat\"><div class=\"k\">Frames Discarded</div><div class=\"v\">{discarded}</div></div>
    </section>

    <h2>Storyboard by Segment</h2>
    <section class=\"grid\">{cards_html}</section>

    <div class=\"foot\">Output FPS: {stats.get('output_fps', OUTPUT_FPS)} · Source: {stats.get('source_video', '')}</div>
  </div>
</body>
</html>
"""

    output_path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    t_start = time.time()

    _LAST_FRAME_GRAY = None
    _LAST_FRAME_HASH = ""
    _LAST_FACE_FOUND = False

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    if not VIDEO_IN.exists():
        raise FileNotFoundError(
            f"Input video not found: {VIDEO_IN}. Place video_sample_1.mov in project root."
        )

    cap = cv2.VideoCapture(str(VIDEO_IN))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Check if video was opened successfully
    if not cap.isOpened() or total == 0:
        cap.release()
        raise RuntimeError(
            f"Failed to read video file: {VIDEO_IN}\n"
            f"The MOV file may be corrupted, in an unsupported format, or incomplete.\n"
            f"OpenCV returned: total_frames={total}, fps={fps_in}, width={fw}, height={fh}\n"
            f"Try re-encoding the MOV to H.264 MP4 first using ffmpeg:\n"
            f"  ffmpeg -i video_sample_1.mov -vcodec libx264 -crf 18 video_sample_1.mp4"
        )
    
    duration = total / fps_in if fps_in > 0 else 0.0
    orig_mb = VIDEO_IN.stat().st_size / 1_000_000

    calibrated_keep, calibrated_discard, calib_samples = auto_calibrate_motion_thresholds(
        cap, fps_in, duration
    )
    MOTION_KEEP_THRESH_RUNTIME = calibrated_keep
    MOTION_DISCARD_THRESH_RUNTIME = calibrated_discard
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print(f"Input: {VIDEO_IN}  |  {total} frames  |  {duration:.1f}s  |  {orig_mb:.1f} MB")
    if calib_samples > 0:
        print(
            f"Auto-calibrated motion thresholds from first 30s: "
            f"discard<{MOTION_DISCARD_THRESH_RUNTIME:.3f}, keep>{MOTION_KEEP_THRESH_RUNTIME:.3f}"
        )

    kept_frames = []
    segments = []
    prev_frame = None
    prev_hash = ""
    last_kept_t = -999.0
    cur_seg = None
    disc_dup = 0
    disc_stat = 0

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts = frame_idx / fps_in if fps_in > 0 else 0.0

        keep, reason, motion, face = should_keep_frame(
            frame, prev_frame, prev_hash, last_kept_t, ts, cascade
        )

        if keep:
            kept_frames.append(frame.copy())
            prev_hash = compute_phash(frame)
            last_kept_t = ts

            if cur_seg is None or (ts - cur_seg["end_sec"]) > 2.5:
                if cur_seg:
                    segments.append(cur_seg)
                cur_seg = {
                    "segment_id": len(segments) + 1,
                    "start_sec": round(ts, 2),
                    "end_sec": round(ts, 2),
                    "frames_in_segment": 1,
                    "reason_kept": reason,
                    "face_count_in_segment": 1 if face else 0,
                    "motion_score_avg": round(motion, 3),
                    "thumbnail_b64": frame_to_b64_thumb(frame),
                }
            else:
                cur_seg["end_sec"] = round(ts, 2)
                cur_seg["frames_in_segment"] += 1
                cur_seg["face_count_in_segment"] += 1 if face else 0
                cur_count = cur_seg["frames_in_segment"]
                cur_avg = cur_seg["motion_score_avg"]
                cur_seg["motion_score_avg"] = round(((cur_avg * (cur_count - 1)) + motion) / cur_count, 3)
        else:
            if "duplicate" in reason:
                disc_dup += 1
            else:
                disc_stat += 1

        prev_frame = frame
        frame_idx += 1

    if cur_seg:
        segments.append(cur_seg)
    cap.release()

    print(f"Kept {len(kept_frames)} / {total} frames across {len(segments)} segments")
    print("Writing compressed video ...")
    write_frames_to_video(kept_frames, VIDEO_OUT, OUTPUT_FPS, (fw, fh))

    comp_mb = VIDEO_OUT.stat().st_size / 1_000_000 if VIDEO_OUT.exists() else 0.0
    t_end = time.time()

    stats = {
        "source_video": str(VIDEO_IN),
        "compressed_video": str(VIDEO_OUT),
        "original_size_mb": round(orig_mb, 2),
        "compressed_size_mb": round(comp_mb, 2),
        "reduction_pct": round((1 - comp_mb / (orig_mb + 1e-9)) * 100, 1),
        "original_duration_sec": round(duration, 2),
        "compressed_duration_sec": round(len(kept_frames) / OUTPUT_FPS, 2),
        "original_fps": round(fps_in, 2),
        "output_fps": OUTPUT_FPS,
        "frames_original": total,
        "frames_kept": len(kept_frames),
        "processing_time_sec": round(t_end - t_start, 2),
        "segments": segments,
        "frames_discarded_reasons": {
            "near_duplicate_phash": disc_dup,
            "low_motion_no_face": disc_stat,
            "total_discarded": total - len(kept_frames),
        },
    }

    with open(SEGMENTS_JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    generate_compression_report(segments, stats, REPORT_HTML_OUT)

    print()
    print("=" * 55)
    print(f"  Done in {stats['processing_time_sec']}s")
    print(f"  Size:     {orig_mb:.1f} MB  ->  {comp_mb:.1f} MB  ({stats['reduction_pct']}% smaller)")
    print(f"  Duration: {duration:.1f}s  ->  {stats['compressed_duration_sec']:.1f}s")
    print(f"  Report  -> {REPORT_HTML_OUT}")
    print(f"  JSON    -> {SEGMENTS_JSON_OUT}")
    print("=" * 55)
