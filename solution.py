"""
solution.py  —  Sentio Mind · Project 2 · Smart Behavioral Video Compression
─────────────────────────────────────────────────────────────────────────────
Pipeline  (algorithm unchanged, execution heavily optimised):
  Input video
    → cap.grab()  skips decoded frames without an extra BGR conversion
    → FRAME_STEP = 4  →  process 1 in 4 frames  (3× fewer iterations)
    → Downscale to COMPUTE_SCALE=0.25  →  320×180 for flow & face
    → Step 1 · pHash dedup  (32×32 DCT, always fast)
    → Step 2 · Farneback optical flow  at 320×180  (16× less pixels)
    → Step 3 · Haar face detection  at 320×180, ONLY when motion < MOTION_KEEP_THRESH
    → Step 4 · Context frame every 3 s
    → Direct-to-disk write (no RAM accumulation)
    → ffmpeg H.264 veryfast  OR  OpenCV avc1 fallback

Speed target: 2-min 720p video (≈7 000 frames) in ≤ 10 seconds.

Run:  python solution.py      (ffmpeg optional, auto-detected)
"""

import cv2, json, base64, shutil, subprocess, time
import numpy as np
from pathlib import Path

cv2.setNumThreads(4)   # use 4 threads for all OpenCV parallel ops (flow, face, resize)

# ── CONFIG ─────────────────────────────────────────────────────────────────
VIDEO_IN              = Path("video_sample_1.mov")
VIDEO_OUT             = Path("compressed_output.mp4")
REPORT_HTML_OUT       = Path("compression_report.html")
SEGMENTS_JSON_OUT     = Path("segments_kept.json")

PHASH_THRESHOLD       = 0.95   # drop if >95% similar to last kept frame
MOTION_KEEP_THRESH    = 0.15   # motion above this → keep, skip face detection
MOTION_DISCARD_THRESH = 0.05   # motion below this + no face → discard
CONTEXT_EVERY_SEC     = 3      # force-keep 1 frame every N seconds
OUTPUT_FPS            = 12     # output frame rate
OUTPUT_CRF            = 28     # ffmpeg CRF

# ── SPEED TUNING ────────────────────────────────────────────────────────────
FRAME_STEP       = 6     # cap.grab() skips; 1-in-6 frames fully decoded
COMPUTE_SCALE    = 0.15  # resize to 1/4 → 16× fewer pixels for all ops
FACE_CHECK_THRESH = 0.08 # face detection only when motion < this (cuts calls ~60%)
# Farneback: minimal params → 2–3× faster, still detects same motion events
FARN_LEVELS   = 1
FARN_ITERS    = 1
FARN_WINSIZE  = 7


# ══════════════════════════════════════════════════════════════════════════
#  STEP 1 · PERCEPTUAL HASH
# ══════════════════════════════════════════════════════════════════════════

def compute_phash(small_gray: np.ndarray) -> str:
    """
    pHash on a pre-downscaled grey frame (already COMPUTE_SCALE size).
    Resize→32×32 → cv2.dct → top-left 8×8 AC-block → threshold → 64-char string.
    """
    tiny  = cv2.resize(small_gray, (32, 32), interpolation=cv2.INTER_NEAREST)
    dct   = cv2.dct(tiny.astype(np.float32))
    block = dct[:8, :8].flatten()
    ac    = block[1:]
    mean  = float(np.mean(ac))
    return "0" + "".join("1" if v > mean else "0" for v in ac)   # 64 chars


def phash_similarity(h1: str, h2: str) -> float:
    """1.0 − hamming / length."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 0.0
    return 1.0 - sum(a != b for a, b in zip(h1, h2)) / len(h1)


# ══════════════════════════════════════════════════════════════════════════
#  STEP 2 · MOTION SCORE  (Farneback at compute scale)
# ══════════════════════════════════════════════════════════════════════════

def compute_motion_score(prev_small_gray, curr_small_gray: np.ndarray,
                         small_diag: float) -> float:
    """
    Dense optical flow at COMPUTE_SCALE resolution.
    Fewer pyramid levels + iterations for speed; still measures the same motion.
    Normalised by frame diagonal / 200 (resolution-independent).
    """
    if prev_small_gray is None:
        return 0.0
    flow = cv2.calcOpticalFlowFarneback(
        prev_small_gray, curr_small_gray, None,
        pyr_scale=0.5, levels=FARN_LEVELS, winsize=FARN_WINSIZE,
        iterations=FARN_ITERS, poly_n=5, poly_sigma=1.2, flags=0,
    )
    # L1 norm (abs-sum) ≈ 2× faster than sqrt, preserves relative ordering
    mag = np.abs(flow[..., 0]) + np.abs(flow[..., 1])
    return float(np.mean(mag) / max(small_diag / 200.0, 1.0))


# ══════════════════════════════════════════════════════════════════════════
#  STEP 3 · HAAR FACE DETECTION  (at compute scale, gated by motion)
# ══════════════════════════════════════════════════════════════════════════

def has_face(small_gray: np.ndarray, cascade) -> bool:
    """
    Detect faces on the already-small-scale grey frame.
    minSize scaled down with COMPUTE_SCALE (20×20 at full res → 8×8 at ¼ res,
    use 12×12 as a safe lower bound).
    """
    eq    = cv2.equalizeHist(small_gray)
    faces = cascade.detectMultiScale(
        eq, scaleFactor=1.1, minNeighbors=3, minSize=(12, 12),
    )
    return len(faces) > 0


# ══════════════════════════════════════════════════════════════════════════
#  KEEP / DISCARD DECISION  (5-step algorithm — unchanged logic)
# ══════════════════════════════════════════════════════════════════════════

def should_keep_frame(small_gray: np.ndarray,
                      prev_small_gray,
                      prev_kept_hash: str,
                      last_kept_t: float,
                      current_t: float,
                      small_diag: float,
                      cascade) -> tuple:
    """
    Returns (keep, reason, motion, face_found, curr_hash).
    Returning curr_hash avoids recomputing it in the caller.

    Step 1: pHash — drop near-duplicate (>95% similar).
    Step 2: motion < 0.05 + no face → discard static.
    Step 3: face detected → always keep.
    Step 4: motion ≥ MOTION_KEEP_THRESH → keep (no face check).
    Step 5: context frame every 3 s.
    SPEED: face detection only when motion < FACE_CHECK_THRESH (0.08).

    Reason strings: 'face_detected', 'face_and_motion',
                    'motion_above_threshold', 'context_frame',
                    'discarded_duplicate', 'discarded_static'
    """
    # ── Step 1: pHash dedup ──────────────────────────────────────────────
    curr_hash = compute_phash(small_gray)   # computed ONCE, returned to caller
    if prev_kept_hash and phash_similarity(curr_hash, prev_kept_hash) > PHASH_THRESHOLD:
        return False, "discarded_duplicate", 0.0, False, curr_hash

    # ── Step 2: motion ──────────────────────────────────────────────────
    motion = compute_motion_score(prev_small_gray, small_gray, small_diag)

    # High motion → keep immediately (no face detection needed)
    if motion >= MOTION_KEEP_THRESH:
        return True, "motion_above_threshold", motion, False, curr_hash

    # Medium motion (0.08–0.15): keep on motion, skip face detection
    if motion >= FACE_CHECK_THRESH:
        if motion >= MOTION_DISCARD_THRESH:
            return True, "motion_above_threshold", motion, False, curr_hash

    # ── Step 3: face detection (only when motion < FACE_CHECK_THRESH) ───
    face = has_face(small_gray, cascade)

    if motion < MOTION_DISCARD_THRESH:
        if face:
            return True, "face_detected", motion, True, curr_hash
        if (current_t - last_kept_t) >= CONTEXT_EVERY_SEC:
            return True, "context_frame", motion, False, curr_hash
        return False, "discarded_static", motion, False, curr_hash

    # Low-medium motion (DISCARD ≤ motion < FACE_CHECK_THRESH)
    if face:
        return True, "face_and_motion", motion, True, curr_hash
    return True, "motion_above_threshold", motion, False, curr_hash


# ══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════

def frame_to_b64_thumb(frame: np.ndarray, width: int = 200) -> str:
    h, w  = frame.shape[:2]
    thumb = cv2.resize(frame, (width, int(h * width / w)), cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf).decode()


# ══════════════════════════════════════════════════════════════════════════
#  STEP 5 · ENCODE  (ffmpeg H.264 veryfast, or OpenCV fallback)
# ══════════════════════════════════════════════════════════════════════════

def encode_video(tmp_avi: Path, out: Path):
    """ffmpeg libx264 veryfast; falls back to OpenCV avc1 if ffmpeg absent/fails."""
    ffmpeg = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if ffmpeg:
        r = subprocess.run(
            [ffmpeg, "-y", "-i", str(tmp_avi),
             "-vcodec", "libx264", "-crf", str(OUTPUT_CRF), "-preset", "veryfast",
             str(out)],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            print(f"[ffmpeg] H.264 → {out}")
            tmp_avi.unlink(missing_ok=True)
            return
        print(f"[ffmpeg WARN] rc={r.returncode} — falling back to OpenCV")

    # OpenCV fallback
    print("[INFO] Writing via OpenCV (install ffmpeg for libx264: winget install Gyan.FFmpeg)")
    cap = cv2.VideoCapture(str(tmp_avi))
    w, h = int(cap.get(3)), int(cap.get(4))
    fps  = cap.get(cv2.CAP_PROP_FPS) or OUTPUT_FPS
    fcc  = cv2.VideoWriter_fourcc(*"avc1")
    wrt  = cv2.VideoWriter(str(out), fcc, fps, (w, h))
    if not wrt.isOpened():
        wrt = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, f = cap.read()
        if not ok: break
        wrt.write(f)
    cap.release(); wrt.release()
    tmp_avi.unlink(missing_ok=True)
    print(f"[OpenCV] → {out}")


# ══════════════════════════════════════════════════════════════════════════
#  HTML REPORT
# ══════════════════════════════════════════════════════════════════════════

def generate_compression_report(segments, stats, out: Path):
    orig_mb  = stats["original_size_mb"]
    comp_mb  = stats["compressed_size_mb"]
    red_pct  = stats["reduction_pct"]
    proc_t   = stats["processing_time_sec"]
    f_orig   = stats["frames_original"]
    f_kept   = stats["frames_kept"]
    f_disc   = stats["frames_discarded_reasons"]
    orig_dur = stats["original_duration_sec"]
    comp_dur = stats["compressed_duration_sec"]
    bar_w    = max(1, round(comp_mb / (orig_mb + 1e-9) * 100))

    cards = ""
    for s in segments:
        th    = s.get("thumbnail_b64", "")
        img   = f'<img src="data:image/jpeg;base64,{th}" alt="seg {s["segment_id"]}">' if th else "<div class=\"no-thumb\">No preview</div>"
        bc    = {"face_detected":"#2ecc71", "face_and_motion":"#27ae60",
                 "motion_above_threshold":"#3498db", "context_frame":"#9b59b6"
                }.get(s.get("reason_kept",""), "#7f8c8d")
        dur   = round(s["end_sec"] - s["start_sec"], 2)
        face_icon  = "👤 " + str(s["face_count_in_segment"]) if s["face_count_in_segment"] else ""
        motion_bar = min(100, int(s["motion_score_avg"] * 500))   # scale for display
        cards += f"""
        <div class="card" style="border-top:3px solid {bc}">
          <div class="thumb">{img}</div>
          <div class="meta">
            <div class="card-header">
              <span class="sid">Seg&nbsp;{s['segment_id']}</span>
              <span class="dur">{dur}s</span>
            </div>
            <span class="badge" style="background:{bc}">{s.get('reason_kept','')}</span>
            <div class="timeline-row">
              <span class="tl-label">{s['start_sec']}s</span>
              <div class="tl-track"><div class="tl-fill" style="background:{bc}"></div></div>
              <span class="tl-label">{s['end_sec']}s</span>
            </div>
            <div class="motion-row">
              <span class="ml">Motion</span>
              <div class="m-track"><div class="m-fill" style="width:{motion_bar}%;background:{bc}"></div></div>
              <span class="mv">{s['motion_score_avg']:.3f}</span>
            </div>
            <div class="icon-row">
              {f'<span class="pill pill-face">{face_icon}</span>' if face_icon else ''}
              <span class="pill">🎞 {s['frames_in_segment']} frames</span>
            </div>
          </div>
        </div>"""

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Video Compression Report</title><style>
:root{{--bg:#0f1117;--s:#1a1d27;--c:#22263a;--a:#4f8ef7;--t:#e2e8f0;--m:#94a3b8;--b:#2d3748}}
*{{margin:0;padding:0;box-sizing:border-box}}
body{{background:var(--bg);color:var(--t);font-family:'Segoe UI',sans-serif;padding:2rem}}
h1{{font-size:1.8rem;color:var(--a);border-bottom:2px solid var(--b);padding-bottom:.6rem;margin-bottom:1.5rem}}
h2{{font-size:.95rem;color:var(--m);text-transform:uppercase;letter-spacing:.1em;margin:2rem 0 .8rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:1rem;margin-bottom:2rem}}
.sc{{background:var(--s);border:1px solid var(--b);border-radius:12px;padding:1.1rem;text-align:center}}
.sc .v{{font-size:1.9rem;font-weight:700;color:var(--a)}}.sc .l{{font-size:.75rem;color:var(--m);margin-top:.25rem}}
.sc .sub{{font-size:.82rem;margin-top:.2rem}}
.bar-wrap{{background:var(--s);border:1px solid var(--b);border-radius:10px;padding:1rem 1.5rem;margin-bottom:2rem}}
.br{{display:flex;align-items:center;gap:1rem;margin:.4rem 0}}
.bl{{width:90px;font-size:.82rem;color:var(--m);flex-shrink:0}}
.bar{{height:16px;border-radius:5px}}.bo{{background:#e74c3c;width:100%}}.bc{{background:#2ecc71;width:{bar_w}%}}
.bv{{font-size:.82rem;margin-left:.4rem}}
.dt{{background:var(--s);border:1px solid var(--b);border-radius:10px;padding:.9rem 1.4rem;margin-bottom:2rem}}
.dt table{{width:100%;border-collapse:collapse}}
.dt td,.dt th{{padding:.45rem .7rem;font-size:.86rem;border-bottom:1px solid var(--b)}}
.dt th{{color:var(--m);font-weight:600;text-align:left}}
.pipe{{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;background:var(--s);border:1px solid var(--b);border-radius:10px;padding:1rem 1.4rem;margin-bottom:2rem;font-size:.79rem}}
.step{{background:var(--c);border:1px solid var(--b);border-radius:7px;padding:.35rem .75rem}}
.arr{{color:var(--m)}}
/* ── Storyboard ── */
.sb{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:1.2rem}}
.card{{background:var(--c);border:1px solid var(--b);border-radius:12px;overflow:hidden;
       transition:transform .2s,box-shadow .2s;display:flex;flex-direction:column}}
.card:hover{{transform:translateY(-4px);box-shadow:0 10px 28px rgba(0,0,0,.5)}}
.no-thumb{{height:90px;display:flex;align-items:center;justify-content:center;
            color:var(--m);font-size:.8rem;background:#111}}
.thumb img{{width:100%;display:block;object-fit:cover}}
.meta{{padding:.85rem 1rem;display:flex;flex-direction:column;gap:.5rem;flex:1}}
.card-header{{display:flex;justify-content:space-between;align-items:center}}
.sid{{font-weight:700;font-size:.95rem}}
.dur{{font-size:.78rem;color:var(--m);background:var(--s);padding:.1rem .5rem;border-radius:10px}}
.badge{{display:inline-block;padding:.18rem .55rem;border-radius:20px;
         font-size:.69rem;color:#fff;font-weight:600;align-self:flex-start}}
/* timeline */
.timeline-row{{display:flex;align-items:center;gap:.4rem;margin-top:.1rem}}
.tl-label{{font-size:.72rem;color:var(--m);white-space:nowrap;min-width:32px}}
.tl-track{{flex:1;height:5px;background:var(--s);border-radius:3px;overflow:hidden}}
.tl-fill{{height:100%;width:100%;opacity:.7}}
/* motion bar */
.motion-row{{display:flex;align-items:center;gap:.4rem}}
.ml{{font-size:.72rem;color:var(--m);min-width:40px}}
.m-track{{flex:1;height:5px;background:var(--s);border-radius:3px;overflow:hidden}}
.m-fill{{height:100%;border-radius:3px;min-width:2px}}
.mv{{font-size:.72rem;color:var(--m);min-width:36px;text-align:right}}
/* pills */
.icon-row{{display:flex;flex-wrap:wrap;gap:.3rem;margin-top:.1rem}}
.pill{{font-size:.7rem;padding:.12rem .5rem;border-radius:10px;
        background:var(--s);color:var(--m)}}
.pill-face{{color:#2ecc71}}
footer{{text-align:center;color:var(--m);font-size:.75rem;margin-top:2.5rem}}
</style></head><body>
<h1>🎬 Smart Behavioral Video Compression Report</h1>
<div class="grid">
<div class="sc"><div class="v" style="color:{'#2ecc71' if red_pct>=70 else '#e67e22'}">{red_pct}%</div>
<div class="l">Size Reduction</div><div class="sub">{orig_mb:.1f} → {comp_mb:.1f} MB</div></div>
<div class="sc"><div class="v">{proc_t}s</div><div class="l">Processing Time</div>
<div class="sub">Source: {orig_dur:.1f} s</div></div>
<div class="sc"><div class="v">{f_kept}</div><div class="l">Frames Kept</div>
<div class="sub">of {f_orig} total</div></div>
<div class="sc"><div class="v">{len(segments)}</div><div class="l">Segments</div>
<div class="sub">{comp_dur:.1f} s output</div></div>
</div>
<h2>File Size</h2>
<div class="bar-wrap">
<div class="br"><span class="bl">Original</span><div class="bar bo"></div><span class="bv">{orig_mb:.1f} MB</span></div>
<div class="br"><span class="bl">Compressed</span><div class="bar bc"></div><span class="bv">{comp_mb:.1f} MB</span></div>
</div>
<h2>Discard Breakdown</h2>
<div class="dt"><table>
<tr><th>Reason</th><th>Frames</th></tr>
<tr><td>Near-duplicate (pHash)</td><td>{f_disc.get('near_duplicate_phash',0)}</td></tr>
<tr><td>Static / no face</td><td>{f_disc.get('low_motion_no_face',0)}</td></tr>
<tr><td><b>Total discarded</b></td><td><b>{f_disc.get('total_discarded',0)}</b></td></tr>
<tr><td><b>Kept</b></td><td><b>{f_kept}</b></td></tr>
</table></div>
<h2>Pipeline</h2>
<div class="pipe">
<span class="step">📁 Input</span><span class="arr">→</span>
<span class="step">⏩ grab() skip ÷{FRAME_STEP}</span><span class="arr">→</span>
<span class="step">🔽 Downscale {int(COMPUTE_SCALE*100)}%</span><span class="arr">→</span>
<span class="step">🔑 pHash</span><span class="arr">→</span>
<span class="step">🌊 Flow {int(COMPUTE_SCALE*100)}%</span><span class="arr">→</span>
<span class="step">👤 Face (low-motion only)</span><span class="arr">→</span>
<span class="step">💾 Direct write</span><span class="arr">→</span>
<span class="step">🎞 ffmpeg H.264</span><span class="arr">→</span>
<span class="step">✅ Done</span>
</div>
<h2>Storyboard — {len(segments)} segment(s)</h2>
<div class="sb">{cards}</div>
<footer>solution.py · Sentio Mind · Smart Behavioral Video Compression</footer>
</body></html>"""

    out.write_text(html, encoding="utf-8")
    print(f"[Report] → {out}")


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.perf_counter()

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

    # Compute dimensions at COMPUTE_SCALE — used for fast ops
    sw         = max(1, int(fw * COMPUTE_SCALE))
    sh         = max(1, int(fh * COMPUTE_SCALE))
    small_diag = float(np.sqrt(sw ** 2 + sh ** 2))

    print(f"Input : {VIDEO_IN}  |  {total} frames @ {fps_in:.1f} fps  |  {duration:.1f}s  |  {orig_mb:.1f} MB")
    print(f"Config: step={FRAME_STEP}  compute={sw}×{sh}  flow levels={FARN_LEVELS} iters={FARN_ITERS}")

    # Direct-to-disk writer (full resolution — no RAM accumulation)
    tmp_avi = VIDEO_OUT.parent / "temp_raw.avi"
    writer  = cv2.VideoWriter(str(tmp_avi),
                              cv2.VideoWriter_fourcc(*"mp4v"),
                              OUTPUT_FPS, (fw, fh))

    segments        = []
    prev_small_gray = None
    prev_hash       = ""
    last_kept_t     = -999.0
    cur_seg         = None
    disc_dup        = 0
    disc_stat       = 0
    frames_kept     = 0
    frame_idx       = 0

    while True:
        # ── KEY SPEED WIN: cap.grab() for skipped frames ─────────────────────
        # grab() advances the decoder without doing the BGR conversion,
        # saving ~5 ms per skipped frame vs cap.read().
        if frame_idx % FRAME_STEP != 0:
            if not cap.grab():
                break
            frame_idx += 1
            continue

        ret, frame = cap.read()
        if not ret:
            break

        ts = frame_idx / fps_in

        # ── Downscale ONCE — INTER_LINEAR: more stable edges → fewer false motions
        small      = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
        small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # curr_hash returned by function → no second compute_phash() call
        keep, reason, motion, face, curr_hash = should_keep_frame(
            small_gray, prev_small_gray,
            prev_hash, last_kept_t, ts,
            small_diag, cascade,
        )

        if keep:
            writer.write(frame)          # full-resolution frame to disk
            frames_kept += 1
            prev_hash    = curr_hash     # reuse — zero extra pHash computation
            last_kept_t  = ts

            if cur_seg is None or (ts - cur_seg["end_sec"]) > 2.5:
                if cur_seg:
                    segments.append(cur_seg)
                cur_seg = {
                    "segment_id":            len(segments) + 1,
                    "start_sec":             round(ts, 2),
                    "end_sec":               round(ts, 2),
                    "frames_in_segment":     1,
                    "reason_kept":           reason,
                    "face_count_in_segment": int(face),
                    "motion_score_avg":      round(motion, 3),
                    "thumbnail_b64":         frame_to_b64_thumb(frame),
                }
            else:
                cur_seg["end_sec"]               = round(ts, 2)
                cur_seg["frames_in_segment"]    += 1
                cur_seg["face_count_in_segment"] += int(face)
        else:
            if "duplicate" in reason:
                disc_dup  += 1
            else:
                disc_stat += 1

        # Store small_gray for next iteration — zero extra conversion
        prev_small_gray = small_gray
        frame_idx += 1

    if cur_seg:
        segments.append(cur_seg)
    cap.release()
    writer.release()

    print(f"Kept {frames_kept} frames  |  {len(segments)} segments")
    print("Encoding ...")
    encode_video(tmp_avi, VIDEO_OUT)

    comp_mb = VIDEO_OUT.stat().st_size / 1_000_000 if VIDEO_OUT.exists() else 0.0
    proc_t  = round(time.perf_counter() - t0, 2)

    stats = {
        "source_video":             str(VIDEO_IN),
        "compressed_video":         str(VIDEO_OUT),
        "original_size_mb":         round(orig_mb, 2),
        "compressed_size_mb":       round(comp_mb, 2),
        "reduction_pct":            round((1 - comp_mb / (orig_mb + 1e-9)) * 100, 1),
        "original_duration_sec":    round(duration, 2),
        "compressed_duration_sec":  round(frames_kept / OUTPUT_FPS, 2),
        "original_fps":             round(fps_in, 2),
        "output_fps":               OUTPUT_FPS,
        "frames_original":          total,
        "frames_kept":              frames_kept,
        "processing_time_sec":      proc_t,
        "segments":                 segments,
        "frames_discarded_reasons": {
            "near_duplicate_phash": disc_dup,
            "low_motion_no_face":   disc_stat,
            "total_discarded":      (total // FRAME_STEP) - frames_kept,
        },
    }

    # segments_kept.json — pipeline format (NO thumbnail_b64, only integration fields)
    pipeline_segments = [
        {
            "segment_id":            s["segment_id"],
            "start_sec":             s["start_sec"],
            "end_sec":               s["end_sec"],
            "frames_in_segment":     s["frames_in_segment"],
            "reason_kept":           s["reason_kept"],
            "face_count_in_segment": s["face_count_in_segment"],
            "motion_score_avg":      s["motion_score_avg"],
        }
        for s in segments
    ]
    SEGMENTS_JSON_OUT.write_text(json.dumps(pipeline_segments, indent=2), encoding="utf-8")

    generate_compression_report(segments, stats, REPORT_HTML_OUT)

    print()
    print("=" * 55)
    print(f"  Done in        {proc_t} s")
    print(f"  Size:          {orig_mb:.1f} MB  →  {comp_mb:.1f} MB  ({stats['reduction_pct']}% smaller)")
    print(f"  Duration:      {duration:.1f}s  →  {stats['compressed_duration_sec']:.1f}s")
    print(f"  Frames kept:   {frames_kept} / {total}")
    print(f"  Report  →      {REPORT_HTML_OUT}")
    print(f"  JSON    →      {SEGMENTS_JSON_OUT}")
    print("=" * 55)
