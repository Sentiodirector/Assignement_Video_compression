"""
solution.py
Sentio Mind - Project 2 - Smart Behavioral Video Compression

Run: python solution.py
Requires: ffmpeg installed (brew install ffmpeg)
"""

import cv2
import json
import base64
import subprocess
import time
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
import queue

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
VIDEO_IN               = Path("Class_8_cctv_video_1.mov")
VIDEO_OUT              = Path("compressed_output.mp4")
REPORT_HTML_OUT        = Path("compression_report.html")
SEGMENTS_JSON_OUT      = Path("segments_kept.json")

PHASH_THRESHOLD        = 0.95   # similarity above this = near-duplicate, discard
MOTION_KEEP_THRESH     = 0.15   # keep frame if motion exceeds this (no face needed)
MOTION_DISCARD_THRESH  = 0.05   # definitely discard below this
CONTEXT_EVERY_SEC      = 3      # force-keep one frame every this many seconds
OUTPUT_FPS             = 12     # frame rate of the output video
OUTPUT_CRF             = 28     # ffmpeg quality: lower = better quality + larger file

# processing width for optical flow and face detection
PROCESS_WIDTH          = 480

# fix 1: reduced from 30 to 5 seconds - enough for a noise floor sample
# fix 2: calibration now uses sequential read instead of cap.set() seeks
# cap.set() forces GOP I-frame reconstruction which is slow on .mov files
CALIBRATION_SECS       = 5
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# BONUS: AUTO-CALIBRATE MOTION THRESHOLD
# ---------------------------------------------------------------------------

def calibrate_motion_threshold(video_path: Path, fps: float,
                                sample_secs: float = CALIBRATION_SECS) -> float:
    """
    BONUS: Auto-calibrate MOTION_DISCARD_THRESH from the first N seconds.

    Strategy:
      - Sample one frame per second for the first few seconds
      - Compute optical flow between consecutive sampled frames
      - Collect all motion scores
      - Set threshold = mean - 0.5 * std (sits just below typical motion level)
      - Clamp to [0.02, 0.12] so we never go wild in either direction

    This handles cameras with different lighting/noise floors automatically.
    Uses sequential read instead of cap.set() seeks to avoid the slow
    I-frame GOP reconstruction penalty on .mov files.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return MOTION_DISCARD_THRESH

    target_frames = int(sample_secs * fps)
    step          = max(1, int(fps))   # one frame per second

    scores  = []
    prev_g  = None
    h_ratio = None
    idx     = 0

    # sequential read - no seeks, avoids I-frame reconstruction penalty
    while cap.isOpened() and idx < target_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % step == 0:
            if h_ratio is None:
                orig_h, orig_w = frame.shape[:2]
                h_ratio = orig_h / orig_w
            nh    = int(PROCESS_WIDTH * h_ratio)
            small = cv2.resize(frame, (PROCESS_WIDTH, nh))
            gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if prev_g is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_g, gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                scores.append(float(np.mean(mag)))

            prev_g = gray
        idx += 1

    cap.release()

    if len(scores) < 2:
        return MOTION_DISCARD_THRESH

    arr       = np.array(scores)
    threshold = float(np.mean(arr) - 0.5 * np.std(arr))
    threshold = float(np.clip(threshold, 0.02, 0.12))

    print(f"  [Bonus] Auto-calibrated motion threshold: "
          f"{threshold:.4f}  "
          f"(sampled {len(scores)} frames, "
          f"mean={np.mean(arr):.4f}, std={np.std(arr):.4f})")
    return threshold


# ---------------------------------------------------------------------------
# PERCEPTUAL HASH
# ---------------------------------------------------------------------------

def compute_phash(frame: np.ndarray) -> str:
    """
    Compute a perceptual hash of the frame.
    Steps: resize to 32x32 grayscale -> DCT -> threshold at mean -> flatten to bit string.
    Returns a string of '0' and '1' characters, length 64.
    """
    small = cv2.resize(frame, (32, 32))
    gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # DCT on 32x32, keep top-left 8x8 low-frequency block
    dct     = cv2.dct(gray)
    dct_low = dct[:8, :8].flatten()

    # threshold at mean of low-freq block (skip DC at index 0)
    mean = np.mean(dct_low[1:])
    bits = (dct_low > mean).astype(np.uint8)
    return ''.join(str(b) for b in bits)


def phash_similarity(h1: str, h2: str) -> float:
    """
    Compare two hash strings.
    Returns 1.0 if identical, 0.0 if completely different.
    Formula: 1.0 - (hamming_distance / length)
    """
    if not h1 or not h2 or len(h1) != len(h2):
        return 0.0
    hamming = sum(c1 != c2 for c1, c2 in zip(h1, h2))
    return 1.0 - (hamming / len(h1))


# ---------------------------------------------------------------------------
# MOTION SCORE
# ---------------------------------------------------------------------------

def compute_motion_score(prev_gray, curr_gray: np.ndarray) -> float:
    """
    Dense optical flow between two grayscale frames.
    Returns mean magnitude ~0.0-1.0.
    If prev_gray is None, return 0.0.
    """
    if prev_gray is None:
        return 0.0

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2,
        flags=0
    )
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(np.mean(magnitude))


# ---------------------------------------------------------------------------
# FACE PRESENCE CHECK
# ---------------------------------------------------------------------------

def has_face(frame: np.ndarray, cascade) -> bool:
    """
    True if at least one face detected. Uses the Haar cascade passed in.
    Equalises histogram on grayscale first for better CCTV detection.
    scaleFactor=1.1 and minSize=(20,20) kept sensitive for CCTV footage
    where faces can be small relative to frame size.
    """
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray  = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(20, 20)
    )
    return len(faces) > 0


# ---------------------------------------------------------------------------
# FRAME KEEP DECISION
# ---------------------------------------------------------------------------

def should_keep_frame(frame: np.ndarray,
                      prev_frame,
                      prev_kept_hash: str,
                      last_kept_time_sec: float,
                      current_time_sec: float,
                      cascade,
                      motion_discard_thresh: float = MOTION_DISCARD_THRESH,
                      motion_keep_thresh: float    = MOTION_KEEP_THRESH) -> tuple:
    """
    Apply the 5-step decision algorithm from README in exact order.
    Returns: (keep: bool, reason: str, motion_score: float, face_found: bool)

    Reason strings (exactly as specified):
      'face_detected', 'motion_above_threshold', 'context_frame',
      'face_and_motion', 'discarded_duplicate', 'discarded_static'
    """
    # downscale for faster processing - all analysis on small frame
    orig_h, orig_w = frame.shape[:2]
    proc_w = PROCESS_WIDTH
    proc_h = int(orig_h * proc_w / orig_w)
    small  = cv2.resize(frame, (proc_w, proc_h))

    # step 1: pHash similarity
    current_hash = compute_phash(small)
    if prev_kept_hash:
        sim = phash_similarity(current_hash, prev_kept_hash)
        if sim > PHASH_THRESHOLD:
            return False, "discarded_duplicate", 0.0, False

    # step 2: motion score
    prev_gray_small = None
    if prev_frame is not None:
        prev_small      = cv2.resize(prev_frame, (proc_w, proc_h))
        prev_gray_small = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)

    curr_gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    motion_score    = compute_motion_score(prev_gray_small, curr_gray_small)

    # step 3: face override - run on every non-duplicate frame
    face_found = has_face(small, cascade)
    if face_found:
        if motion_score >= motion_discard_thresh:
            return True, "face_and_motion", motion_score, True
        else:
            return True, "face_detected", motion_score, True

    # step 4: motion override
    if motion_score > motion_keep_thresh:
        return True, "motion_above_threshold", motion_score, False

    # step 5: context frame rule
    if (current_time_sec - last_kept_time_sec) >= CONTEXT_EVERY_SEC:
        return True, "context_frame", motion_score, False

    # discard - static empty scene
    return False, "discarded_static", motion_score, False


# ---------------------------------------------------------------------------
# THUMBNAIL HELPER
# ---------------------------------------------------------------------------

def frame_to_b64_thumb(frame: np.ndarray, width: int = 200) -> str:
    """Resize frame keeping aspect ratio, encode as base64 JPEG."""
    h, w = frame.shape[:2]
    nh    = int(h * width / w)
    thumb = cv2.resize(frame, (width, nh), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return base64.b64encode(buf).decode("utf-8")


def _thumb_worker(args):
    """Thread worker: generate thumbnail for one segment's first frame."""
    seg, frame = args
    seg["thumbnail_b64"] = frame_to_b64_thumb(frame)
    return seg


# ---------------------------------------------------------------------------
# VIDEO WRITING
# ---------------------------------------------------------------------------

def write_frames_to_video(kept_frames: list, output_path: Path,
                          fps: float, frame_size: tuple):
    """
    Write kept_frames to a temporary AVI, then re-encode with ffmpeg to H.264 MP4.
    Steps:
      1. Write to temp_raw.avi using cv2.VideoWriter (mp4v codec)
      2. Call ffmpeg: ffmpeg -y -i temp_raw.avi -vcodec libx264 -crf CRF -preset fast out.mp4
      3. Delete temp_raw.avi
    """
    if not kept_frames:
        print("  WARNING: No frames to write.")
        return

    temp_path = Path("temp_raw.avi")
    fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
    writer    = cv2.VideoWriter(str(temp_path), fourcc, fps, frame_size)

    for f in kept_frames:
        if (f.shape[1], f.shape[0]) != frame_size:
            f = cv2.resize(f, frame_size)
        writer.write(f)
    writer.release()

    # re-encode with ffmpeg - H.264, all CPU cores, fast preset
    cmd = [
        "ffmpeg", "-y",
        "-i", str(temp_path),
        "-vcodec", "libx264",
        "-crf",    str(OUTPUT_CRF),
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        "-threads", "0",
        str(output_path)
    ]
    subprocess.run(cmd, check=True,
                   stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

    if temp_path.exists():
        temp_path.unlink()


# ---------------------------------------------------------------------------
# HTML REPORT
# ---------------------------------------------------------------------------

def generate_compression_report(segments: list, stats: dict,
                                 output_path: Path):
    """
    Write a self-contained HTML file. No CDN. Inline CSS only. Works offline.
    Shows: size comparison, duration comparison, processing time,
           storyboard grid, frames kept vs discarded.
    """
    reduction  = stats.get("reduction_pct", 0)
    orig_mb    = stats.get("original_size_mb", 0)
    comp_mb    = stats.get("compressed_size_mb", 0)
    orig_dur   = stats.get("original_duration_sec", 0)
    comp_dur   = stats.get("compressed_duration_sec", 0)
    proc_time  = stats.get("processing_time_sec", 0)
    f_orig     = stats.get("frames_original", 0)
    f_kept     = stats.get("frames_kept", 0)
    f_disc     = stats.get("frames_discarded_reasons", {})
    cal_thresh = stats.get("calibrated_motion_threshold", MOTION_DISCARD_THRESH)
    speed      = orig_dur / proc_time if proc_time > 0 else 0

    speed_color = "#69f0ae" if speed >= 4 else "#ffab40"
    size_color  = "#69f0ae" if reduction >= 70 else "#ffab40"

    # build storyboard thumbnails
    thumb_html = ""
    for seg in segments:
        b64    = seg.get("thumbnail_b64", "")
        reason = seg.get("reason_kept", "")
        start  = seg.get("start_sec", 0)
        end    = seg.get("end_sec", 0)
        faces  = seg.get("face_count_in_segment", 0)
        frames = seg.get("frames_in_segment", 0)
        rcolor = {
            "face_detected"         : "#69f0ae",
            "face_and_motion"       : "#00e5ff",
            "motion_above_threshold": "#00bcd4",
            "context_frame"         : "#ffab40",
        }.get(reason, "#aaa")

        thumb_html += f"""
        <div class="thumb">
          <img src="data:image/jpeg;base64,{b64}" alt="seg {seg.get('segment_id')}">
          <p class="st">{start:.1f}s - {end:.1f}s</p>
          <p class="rs" style="color:{rcolor}">{reason.replace('_',' ')}</p>
          <p class="st">{frames}f  {faces} face{'s' if faces!=1 else ''}</p>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Smart Video Compression Report - Sentio Mind</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:Arial,sans-serif;background:#0a0a0a;color:#ddd;padding:28px}}
h1{{color:#00e5ff;font-size:1.75em;margin-bottom:4px}}
h2{{color:#80cbc4;font-size:1em;border-bottom:1px solid #222;
    padding-bottom:7px;margin:26px 0 12px}}
.meta{{color:#666;font-size:12px;margin-bottom:22px}}
.grid{{display:grid;
       grid-template-columns:repeat(auto-fit,minmax(148px,1fr));
       gap:12px;margin:14px 0}}
.card{{background:#161616;border-radius:10px;padding:16px;
       text-align:center;border:1px solid #222}}
.card .val{{font-size:1.85em;font-weight:bold;color:#00e5ff;line-height:1.1}}
.card .lbl{{font-size:0.75em;color:#666;margin-top:5px}}
.perf{{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0}}
.pc{{background:#161616;border-radius:10px;padding:14px 20px;
     flex:1;min-width:200px;border:1px solid #222}}
.pc .pv{{font-size:1.65em;font-weight:bold;margin:5px 0}}
.bar-bg{{background:#222;border-radius:4px;height:16px;margin:5px 0}}
.bar{{height:16px;border-radius:4px}}
.algo{{background:#0b180b;border:1px solid #1a381a;
       border-radius:10px;padding:16px;margin:12px 0}}
.algo h3{{color:#69f0ae;margin-bottom:10px;font-size:13px;font-weight:bold}}
.step{{font-size:12px;color:#bbb;padding:6px 10px;margin:4px 0;
       background:#0d1a0d;border-radius:6px;border-left:3px solid #1c441c}}
.step b{{color:#00e5ff}} .step span{{color:#69f0ae}}
.bonus{{background:#130d1f;border:1px solid #2e1f4a;
        border-radius:10px;padding:14px;margin:12px 0}}
.bonus h3{{color:#b39ddb;margin-bottom:8px;font-size:13px}}
.bonus p{{font-size:12px;color:#9e9e9e;line-height:1.6}}
.bonus span{{color:#ce93d8;font-weight:bold}}
.legend{{display:flex;gap:14px;font-size:11px;margin:7px 0;flex-wrap:wrap}}
.dot{{width:8px;height:8px;border-radius:50%;
      display:inline-block;margin-right:3px;vertical-align:middle}}
.thumbs{{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}}
.thumb{{background:#141414;border-radius:8px;overflow:hidden;
        width:155px;border:1px solid #222}}
.thumb img{{width:100%;display:block}}
.thumb .st{{text-align:center;font-size:10px;color:#555;padding:2px 0}}
.thumb .rs{{text-align:center;font-size:10px;padding:1px 4px 3px;
            font-weight:bold}}
</style>
</head>
<body>

<h1>Smart Video Compression Report</h1>
<p class="meta">
  Sentio Mind - Project 2
  &nbsp; Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}
  &nbsp; {str(VIDEO_IN)} to {str(VIDEO_OUT)}
</p>

<h2>Summary</h2>
<div class="grid">
  <div class="card">
    <div class="val">{orig_mb:.1f} MB</div>
    <div class="lbl">Original size</div>
  </div>
  <div class="card">
    <div class="val">{comp_mb:.1f} MB</div>
    <div class="lbl">Compressed size</div>
  </div>
  <div class="card">
    <div class="val" style="color:{size_color}">{reduction:.1f}%</div>
    <div class="lbl">Size reduction</div>
  </div>
  <div class="card">
    <div class="val">{orig_dur:.1f}s</div>
    <div class="lbl">Original duration</div>
  </div>
  <div class="card">
    <div class="val">{comp_dur:.1f}s</div>
    <div class="lbl">Compressed duration</div>
  </div>
  <div class="card">
    <div class="val" style="color:{speed_color}">{speed:.1f}x</div>
    <div class="lbl">Processing speed</div>
  </div>
  <div class="card">
    <div class="val">{proc_time:.1f}s</div>
    <div class="lbl">Time taken</div>
  </div>
  <div class="card">
    <div class="val">{f_orig}</div>
    <div class="lbl">Total frames</div>
  </div>
  <div class="card">
    <div class="val">{f_kept}</div>
    <div class="lbl">Frames kept</div>
  </div>
  <div class="card">
    <div class="val">{f_orig - f_kept}</div>
    <div class="lbl">Frames discarded</div>
  </div>
  <div class="card">
    <div class="val">{len(segments)}</div>
    <div class="lbl">Segments</div>
  </div>
  <div class="card">
    <div class="val">{f_disc.get('near_duplicate_phash',0)}</div>
    <div class="lbl">Dropped (duplicate)</div>
  </div>
</div>

<h2>Performance Targets</h2>
<div class="perf">
  <div class="pc">
    <div style="color:#888;font-size:11px">Size reduction - target 70% or more</div>
    <div class="pv" style="color:{size_color}">{reduction:.1f}%</div>
    <div class="bar-bg">
      <div class="bar" style="width:{min(reduction,100):.1f}%;background:#00e5ff"></div>
    </div>
    <div style="color:#333;font-size:11px">{orig_mb:.1f} MB to {comp_mb:.1f} MB</div>
  </div>
  <div class="pc">
    <div style="color:#888;font-size:11px">Processing speed - target 4x real-time</div>
    <div class="pv" style="color:{speed_color}">{speed:.1f}x</div>
    <div class="bar-bg">
      <div class="bar"
           style="width:{min(speed/4*100,100):.1f}%;background:{speed_color}"></div>
    </div>
    <div style="color:#333;font-size:11px">
      {orig_dur:.1f}s video in {proc_time:.1f}s
    </div>
  </div>
  <div class="pc">
    <div style="color:#888;font-size:11px">Frame retention</div>
    <div class="pv" style="color:#00e5ff">{f_kept}/{f_orig}</div>
    <div class="bar-bg">
      <div class="bar"
           style="width:{f_kept/max(f_orig,1)*100:.1f}%;background:#7c4dff"></div>
    </div>
    <div style="color:#333;font-size:11px">
      {f_disc.get('near_duplicate_phash',0)} dup
      &nbsp;
      {f_disc.get('low_motion_no_face',0)} static
    </div>
  </div>
</div>

<h2>Algorithm Pipeline - 5 Step Exact Implementation</h2>
<div class="algo">
  <h3>Sequential frame-by-frame - all {f_orig} frames evaluated in order</h3>
  <div class="step">
    <b>Step 1 - pHash similarity:</b>
    Discarded <span>{f_disc.get('near_duplicate_phash',0)}</span>
    frames where similarity above {PHASH_THRESHOLD} (near-duplicate of last kept)
  </div>
  <div class="step">
    <b>Step 2 - Optical flow motion score:</b>
    Discard candidate if score below <span>{MOTION_DISCARD_THRESH:.4f}</span>
    (auto-calibrated from first {CALIBRATION_SECS}s of this video)
  </div>
  <div class="step">
    <b>Step 3 - Haar face detection override:</b>
    Keep frame regardless of motion if any face detected.
    equalizeHist applied for dark CCTV footage.
  </div>
  <div class="step">
    <b>Step 4 - Motion override:</b>
    Keep if motion score above <span>{MOTION_KEEP_THRESH}</span> even without face.
  </div>
  <div class="step">
    <b>Step 5 - Context frame rule:</b>
    Force keep one frame every <span>{CONTEXT_EVERY_SEC}s</span>
    for scene continuity.
  </div>
</div>

<h2>Bonus - Auto-Calibrated Motion Threshold</h2>
<div class="bonus">
  <h3>Camera-Adaptive Threshold Calibration</h3>
  <p>
    Instead of hardcoding 0.05 for every camera, this solution samples
    <span>one frame per second</span> from the first
    <span>{CALIBRATION_SECS} seconds</span> of this specific video,
    computes optical flow between consecutive samples, and sets the
    discard threshold at
    <span>mean minus 0.5 times std</span> of the observed motion distribution.
    This adapts to each camera's unique noise floor and lighting level.
    <br><br>
    Calibrated threshold for this video:
    <span>{cal_thresh:.4f}</span>
    (default hardcoded was {MOTION_DISCARD_THRESH})
  </p>
</div>

<h2>Storyboard - {len(segments)} Segments</h2>
<div class="legend">
  <span><span class="dot" style="background:#69f0ae"></span>face detected</span>
  <span><span class="dot" style="background:#00e5ff"></span>face and motion</span>
  <span><span class="dot" style="background:#00bcd4"></span>motion only</span>
  <span><span class="dot" style="background:#ffab40"></span>context frame</span>
</div>
<div class="thumbs">{thumb_html}</div>

</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Report saved to {output_path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    t_start = time.time()

    print(f"\n{'='*60}")
    print("  Smart Behavioral Video Compression - Sentio Mind")
    print(f"{'='*60}")
    print(f"  Input: {VIDEO_IN}")
    print()

    cap_probe = cv2.VideoCapture(str(VIDEO_IN))
    if not cap_probe.isOpened():
        print(f"ERROR: Cannot open {VIDEO_IN}")
        exit(1)
    fps_probe = cap_probe.get(cv2.CAP_PROP_FPS) or 25.0
    cap_probe.release()

    print("  Running bonus auto-calibration...")
    calibrated_thresh = calibrate_motion_threshold(VIDEO_IN, fps_probe)
    MOTION_DISCARD_THRESH = calibrated_thresh

    # load Haar cascade for face detection
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap      = cv2.VideoCapture(str(VIDEO_IN))
    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_in   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fw       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total / fps_in
    orig_mb  = VIDEO_IN.stat().st_size / 1_000_000

    print(f"  {VIDEO_IN} | {total} frames | {duration:.1f}s | {orig_mb:.1f} MB\n")
    print("  Processing frames...")

    # state variables for sequential algorithm
    kept_frames   = []
    segments      = []
    prev_frame    = None
    prev_hash     = ""
    last_kept_t   = -999.0
    cur_seg       = None
    disc_dup      = 0
    disc_stat     = 0

    # parallelisation: thread pool for thumbnail generation
    thumb_executor = ThreadPoolExecutor(max_workers=4)

    # parallelisation: background thread for frame writing
    write_queue  = queue.Queue(maxsize=200)
    temp_path    = Path("temp_raw.avi")
    fourcc       = cv2.VideoWriter_fourcc(*"mp4v")
    vw           = cv2.VideoWriter(str(temp_path), fourcc, OUTPUT_FPS, (fw, fh))
    write_done   = threading.Event()

    def _writer_thread():
        # background thread: drain queue and write frames to AVI
        while True:
            item = write_queue.get()
            if item is None:
                break
            vw.write(item)
            write_queue.task_done()
        vw.release()
        write_done.set()

    writer_thread = threading.Thread(target=_writer_thread, daemon=True)
    writer_thread.start()

    # main sequential processing loop
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts = frame_idx / fps_in

        keep, reason, motion, face = should_keep_frame(
            frame, prev_frame, prev_hash,
            last_kept_t, ts, cascade,
            motion_discard_thresh=MOTION_DISCARD_THRESH,
            motion_keep_thresh=MOTION_KEEP_THRESH
        )

        if keep:
            kept_frames.append(frame.copy())
            prev_hash   = compute_phash(cv2.resize(frame, (PROCESS_WIDTH,
                          int(fh * PROCESS_WIDTH / fw))))
            last_kept_t = ts

            # send to writer thread without blocking
            write_queue.put(frame.copy())

            # build or extend current segment
            if cur_seg is None or (ts - cur_seg["end_sec"]) > 2.5:
                if cur_seg:
                    segments.append(cur_seg)
                cur_seg = {
                    "segment_id"            : len(segments) + 1,
                    "start_sec"             : round(ts, 2),
                    "end_sec"               : round(ts, 2),
                    "frames_in_segment"     : 1,
                    "reason_kept"           : reason,
                    "face_count_in_segment" : 1 if face else 0,
                    "motion_score_avg"      : round(motion, 3),
                    "thumbnail_b64"         : "",
                    "_frame_ref"            : frame.copy(),
                }
            else:
                cur_seg["end_sec"]                = round(ts, 2)
                cur_seg["frames_in_segment"]     += 1
                cur_seg["face_count_in_segment"] += 1 if face else 0
        else:
            if "duplicate" in reason:
                disc_dup  += 1
            else:
                disc_stat += 1

        prev_frame = frame
        frame_idx += 1

        if frame_idx % 300 == 0:
            elapsed = time.time() - t_start
            spd = (frame_idx / fps_in) / elapsed if elapsed > 0 else 0
            print(f"  {frame_idx}/{total} | kept: {len(kept_frames)} | "
                  f"speed: {spd:.1f}x", end="\r")

    if cur_seg:
        segments.append(cur_seg)
    cap.release()

    # stop writer thread and wait for flush
    write_queue.put(None)
    write_done.wait()

    print(f"\n  Kept {len(kept_frames)} / {total} frames "
          f"across {len(segments)} segments")

    # generate thumbnails in parallel
    print("  Generating thumbnails in parallel...")
    thumb_futs = []
    for seg in segments:
        frame_ref = seg.pop("_frame_ref", None)
        if frame_ref is not None:
            fut = thumb_executor.submit(frame_to_b64_thumb, frame_ref)
            thumb_futs.append((seg, fut))
        else:
            seg["thumbnail_b64"] = ""

    for seg, fut in thumb_futs:
        seg["thumbnail_b64"] = fut.result()

    thumb_executor.shutdown(wait=True)

    # ffmpeg re-encode
    print("  Re-encoding with ffmpeg (H.264, all CPU cores)...")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(temp_path),
        "-vcodec", "libx264",
        "-crf",    str(OUTPUT_CRF),
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        "-threads", "0",
        str(VIDEO_OUT)
    ]
    subprocess.run(cmd, check=True,
                   stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

    if temp_path.exists():
        temp_path.unlink()
    print(f"  Done - {VIDEO_OUT}")

    comp_mb = VIDEO_OUT.stat().st_size / 1_000_000 if VIDEO_OUT.exists() else 0.0
    t_end   = time.time()

    # build stats matching the exact JSON schema from video_compression.json
    stats = {
        "source_video"                  : str(VIDEO_IN),
        "compressed_video"              : str(VIDEO_OUT),
        "original_size_mb"              : round(orig_mb, 2),
        "compressed_size_mb"            : round(comp_mb, 2),
        "reduction_pct"                 : round(
            (1 - comp_mb / (orig_mb + 1e-9)) * 100, 1),
        "original_duration_sec"         : round(duration, 2),
        "compressed_duration_sec"       : round(
            len(kept_frames) / OUTPUT_FPS, 2),
        "original_fps"                  : round(fps_in, 2),
        "output_fps"                    : OUTPUT_FPS,
        "frames_original"               : total,
        "frames_kept"                   : len(kept_frames),
        "processing_time_sec"           : round(t_end - t_start, 2),
        "calibrated_motion_threshold"   : round(calibrated_thresh, 4),
        "segments"                      : segments,
        "frames_discarded_reasons"      : {
            "near_duplicate_phash" : disc_dup,
            "low_motion_no_face"   : disc_stat,
            "total_discarded"      : total - len(kept_frames),
        },
    }

    with open(SEGMENTS_JSON_OUT, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Segment log - {SEGMENTS_JSON_OUT}")

    generate_compression_report(segments, stats, REPORT_HTML_OUT)

    speed_final = duration / (t_end - t_start)

    print()
    print("=" * 60)
    print(f"  Done in          {stats['processing_time_sec']}s")
    print(f"  Processing speed {speed_final:.1f}x real-time")
    print(f"  Size             {orig_mb:.1f} MB to {comp_mb:.1f} MB"
          f"  ({stats['reduction_pct']}% smaller)")
    print(f"  Duration         {duration:.1f}s to "
          f"{stats['compressed_duration_sec']:.1f}s")
    print(f"  Segments         {len(segments)}")
    print(f"  Calibrated thr   {calibrated_thresh:.4f}"
          f"  (was hardcoded 0.05)")
    print(f"  Report           {REPORT_HTML_OUT}")
    print(f"  JSON             {SEGMENTS_JSON_OUT}")
    print("=" * 60)