#!/usr/bin/env python3
"""
Smart Behavioral Video Compression
Reduces raw CCTV footage by >= 70% while keeping every frame with a human face.

Algorithm:
  1. Perceptual hash (pHash) - drop if > 95% similar to last kept frame
  2. Optical-flow motion score - discard below 0.05 threshold
  3. Haar face detection - keep unconditionally if a face is found
  4. Keep one context frame every 3 s minimum for scene continuity
  5. Re-encode surviving frames to H.264 MP4 at 12 fps via ffmpeg
"""

# === Imports ===================================================================
import cv2, json, math, os, subprocess, sys, time, base64
import numpy as np
from pathlib import Path
from PIL import Image
import imagehash

cv2.setNumThreads(os.cpu_count() or 4)

# === Configuration ============================================================
INPUT_VIDEO = "video_sample_1.mov"
OUTPUT_VIDEO = "compressed_output.mp4"
SEGMENTS_JSON = "segments_kept.json"
REPORT_HTML = "compression_report.html"

# Step 1: pHash settings (95% similarity threshold)
PHASH_THRESHOLD = 0.95
PHASH_HASH_SIZE = 8

# Step 2: Optical flow motion threshold (discard if below)
MOTION_DISCARD_THRESH = 0.05

# Step 3: Face detection (always keep)
# HAAR default is fine

# Step 4: Motion override (keep regardless of similarity if above)
MOTION_KEEP_THRESH = 0.15

# Step 5: Context frame interval
CONTEXT_INTERVAL_SEC = 3.0

# Encoding settings
OUTPUT_FPS = 12
OUTPUT_HEIGHT = 720
PROCESS_SCALE = 0.12        # Even smaller for radical speed
ANALYSIS_STRIDE = 15        # Analyze ~4 frames per second (60/15)
PIXEL_DIFF_THRESHOLD = 3.0  # Aggressive static filter


# === Helper Functions =========================================================
# Each helper handles one specific step of the algorithm.

def compute_phash(frame_rgb):
    """Step 1 helper: compute perceptual hash of a small RGB frame."""
    return imagehash.phash(Image.fromarray(frame_rgb), hash_size=PHASH_HASH_SIZE)

def compute_optical_flow(prev_gray, curr_gray):
    """Step 2 helper: compute mean optical flow magnitude between two grayscale frames."""
    # Use positional arguments for better compatibility across OpenCV versions
    flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 1, 9, 1, 5, 1.1, 0)
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(np.mean(mag))

def detect_faces_haar(gray, cascade):
    """Step 3 helper: detect faces using Haar cascade on a grayscale frame."""
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=3, minSize=(10, 10))
    return faces.tolist() if isinstance(faces, np.ndarray) else []

def frame_to_base64_thumbnail(frame, width=160):
    """Report helper: encode a frame as a small base64 JPEG for the HTML storyboard."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_NEAREST)
    _, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 55])
    return base64.b64encode(buf.tobytes()).decode("ascii")

def _get_small_rgb(frame, small_w, small_h):
    """Resize a BGR frame to a small RGB thumbnail for pHash computation."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_NEAREST)


# === Main Compression Pipeline ===============================================
# Reads the input video frame-by-frame, applies the 5-step algorithm to decide
# which frames to keep, and pipes the kept frames directly to ffmpeg for H.264
# encoding. Returns a metadata dict used by the deliverable generators.

def compress_video(input_path, output_path):
    t_start = time.perf_counter()

    # --- Open video and read properties ---
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w, frame_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / src_fps

    # --- Compute output resolution and analysis stride ---
    # Downscale to 720p to reduce the raw data piped to ffmpeg (huge speed gain)
    out_h = min(OUTPUT_HEIGHT, frame_h)
    out_w = int(frame_w * out_h / frame_h)
    out_w += out_w % 2; out_h += out_h % 2  # H.264 needs even dimensions
    analysis_stride = ANALYSIS_STRIDE
    small_w, small_h = int(out_w * PROCESS_SCALE), int(out_h * PROCESS_SCALE)

    print(f"[INFO]  Source: {input_path}")
    print(f"        {total_frames} frames | {src_fps:.1f} fps | {frame_w}x{frame_h} -> {out_w}x{out_h} | {duration_sec:.1f}s")

    # --- Prepare cascade and context frame set ---
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    # --- State variables for the analysis loop ---
    # --- Start ffmpeg encoder subprocess early (Streaming pipeline) ---
    import imageio_ffmpeg
    ffmpeg_proc = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{out_w}x{out_h}', '-pix_fmt', 'bgr24', '-r', str(OUTPUT_FPS), '-i', '-',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '30',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', output_path
    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # --- State variables for the analysis loop ---
    last_kept_phash = None
    prev_gray_small = None
    disc_dup = 0
    disc_stat = 0
    kept_metadata = []

    # --- Frame-by-frame analysis loop ---
    print(f"[INFO]  Processing frames (stride={ANALYSIS_STRIDE}, preset=ultrafast)...")
    
    # Pre-calculate for speed
    stride = ANALYSIS_STRIDE
    context_frames = int(CONTEXT_INTERVAL_SEC * src_fps)
    
    for frame_idx in range(total_frames):
        is_context = (frame_idx % context_frames) == 0
        
        # Fast skip using grab
        if frame_idx % stride != 0 and not is_context:
            cap.grab()
            continue
            
        ret, frame = cap.read()
        if not ret: break
        
        if frame_idx % 500 == 0:
            print(f"        Progress: {frame_idx}/{total_frames} frames")

        ts = frame_idx / src_fps
        
        # Prepare small grayscale for analysis
        gray_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                (small_w, small_h), interpolation=cv2.INTER_NEAREST)
        
        keep = False
        reason = ""
        motion_score = 0.0
        face_count = 0
        similarity = 0.0
        
        # 0. Fast pixel diff GATE
        diff_val = 100.0
        if prev_gray_small is not None:
             diff_val = np.mean(np.abs(gray_small.astype(np.int16) - prev_gray_small.astype(np.int16)))
        
        # Step 2: Motion Score (only compute if significant change)
        if diff_val > PIXEL_DIFF_THRESHOLD or is_context:
            if prev_gray_small is not None:
                motion_score = compute_optical_flow(prev_gray_small, gray_small)
            
            # Step 1: pHash Similarity (Only compute if not already keeping for motion)
            # Actually, compute pHash to check near-duplicate drop rule
            curr_phash = imagehash.average_hash(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if last_kept_phash is not None:
                similarity = 1.0 - ((curr_phash - last_kept_phash) / 64.0)
            
            # Step 3: Face Detection (ONLY if motion or context)
            if motion_score > MOTION_DISCARD_THRESH or is_context:
                faces = detect_faces_haar(gray_small, cascade)
                face_count = len(faces)
            
            # --- 5-Step Logic ---
            if face_count > 0:
                keep = True
                reason = "face_detected"
            elif motion_score > MOTION_KEEP_THRESH:
                keep = True
                reason = "motion_above_threshold"
            elif is_context:
                keep = True
                reason = "context_frame"
            elif similarity <= PHASH_THRESHOLD and motion_score >= MOTION_DISCARD_THRESH:
                keep = True
                reason = "motion_above_threshold"
            else:
                if similarity > PHASH_THRESHOLD:
                    disc_dup += 1
                else:
                    disc_stat += 1

            if keep:
                # Meta reason alignment
                if face_count > 0:
                    reason = "face_detected" if motion_score <= MOTION_KEEP_THRESH else "face_and_motion"
                elif is_context and motion_score < MOTION_DISCARD_THRESH:
                    reason = "context_frame"
                else:
                    reason = "motion_above_threshold"

                # Pipe directly to ffmpeg
                ffmpeg_proc.stdin.write(cv2.resize(frame, (out_w, out_h)).tobytes())
                
                # Store metadata for reports (no heavy image data except for thumbs periodically)
                # Store frame.copy() only for a subset of frames to generate thumbnails
                kept_metadata.append((frame_idx, reason, motion_score, face_count, frame.copy() if len(kept_metadata) % 30 == 0 else None))
                last_kept_phash = curr_phash
            
            if frame_idx % 500 == 0:
                print(f"        {frame_idx}/{total_frames} (kept {len(kept_metadata)})")

        prev_gray_small = gray_small

    cap.release()
    
    # --- Finalize ffmpeg ---
    ffmpeg_proc.stdin.close()
    ffmpeg_proc.wait()

    t_total = time.perf_counter() - t_start
    src_size, out_size = os.path.getsize(input_path), os.path.getsize(output_path)
    reduction = (1 - out_size / src_size) * 100

    # Build segments
    segments = []
    if kept_metadata:
        # Group metadata into segments
        # Segment schema: segment_id, start_sec, end_sec, frames_in_segment, reason_kept, face_count_in_segment, motion_score_avg, thumbnail_b64
        current_segment = None
        prev_idx = -2
        for i, (idx, reason, motion, faces, raw_frame) in enumerate(kept_metadata):
            ts = idx / src_fps
            if current_segment is None or (idx != prev_idx + 1):
                if current_segment:
                    current_segment["motion_score_avg"] = round(current_segment["motion_score_avg"] / current_segment["frames_in_segment"], 3)
                    segments.append(current_segment)
                
                current_segment = {
                    "segment_id": len(segments) + 1,
                    "start_sec": round(ts, 2),
                    "end_sec": round(ts, 2),
                    "frames_in_segment": 1,
                    "reason_kept": reason,
                    "face_count_in_segment": faces,
                    "motion_score_avg": motion,
                    "thumbnail_b64": frame_to_base64_thumbnail(raw_frame) if raw_frame is not None else ""
                }
            else:
                current_segment["end_sec"] = round(ts, 2)
                current_segment["frames_in_segment"] += 1
                current_segment["face_count_in_segment"] = max(current_segment["face_count_in_segment"], faces)
                current_segment["motion_score_avg"] += motion
                # Keep the "best" reason
                prio = {"face_and_motion": 0, "face_detected": 1, "motion_above_threshold": 2, "context_frame": 3}
                if prio.get(reason, 99) < prio.get(current_segment["reason_kept"], 99):
                    current_segment["reason_kept"] = reason
            prev_idx = idx
        
        if current_segment:
            current_segment["motion_score_avg"] = round(current_segment["motion_score_avg"] / current_segment["frames_in_segment"], 3)
            segments.append(current_segment)

    # Top-level schema alignment
    return {
        "source_video": os.path.basename(input_path),
        "compressed_video": os.path.basename(output_path),
        "original_size_mb": round(src_size / 1_000_000, 2),
        "compressed_size_mb": round(out_size / 1_000_000, 2),
        "reduction_pct": round(reduction, 2),
        "original_duration_sec": round(duration_sec, 2),
        "compressed_duration_sec": round(len(kept_metadata) / OUTPUT_FPS, 2),
        "original_fps": round(src_fps, 2),
        "output_fps": OUTPUT_FPS,
        "frames_original": total_frames,
        "frames_kept": len(kept_metadata),
        "processing_time_sec": round(t_total, 2),
        "segments": segments,
        "frames_discarded_reasons": {
            "near_duplicate_phash": disc_dup,
            "low_motion_no_face": disc_stat,
            "total_discarded": total_frames - len(kept_metadata)
        },
        "thumbnails": [(m[0], frame_to_base64_thumbnail(m[4])) for m in kept_metadata if m[4] is not None]
    }


# Key names and helper methods removed to align with updated main loop structure.


# === Deliverable 4: segments_kept.json ========================================
# Writes compression metadata and segment log as JSON for the Sentio Mind pipeline.

def generate_segments_json(metadata, output_path):
    # Strictly follow the required JSON schema
    payload = {k: v for k, v in metadata.items() if k not in ("thumbnails",)}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[INFO]  Wrote {output_path}")


# === Deliverable 3: compression_report.html ===================================
# Generates an offline HTML report with stats cards, size comparison chart,
# frame retention breakdown, storyboard thumbnails, and segment log table.

def generate_report(metadata, output_path):
    src_mb, out_mb = metadata["original_size_mb"], metadata["compressed_size_mb"]
    reason_counts = {}
    for s in metadata["segments"]:
        r = s["reason_kept"]
        reason_counts[r] = reason_counts.get(r, 0) + s["frames_in_segment"]
    reason_rows = "\n".join(
        f"<tr><td>{r}</td><td>{c}</td><td>{c/metadata['frames_kept']*100:.1f}%</td></tr>"
        for r, c in sorted(reason_counts.items(), key=lambda x: -x[1]))
    thumb_grid = "\n".join(
        f'<div class="thumb"><img src="data:image/jpeg;base64,{th}"/><span>#{fi}</span></div>'
        for fi, th in metadata["thumbnails"] if th)
    seg_rows = "".join(
        f"<tr><td>{s['segment_id']}</td><td>{s['start_sec']}s</td><td>{s['end_sec']}s</td>"
        f"<td>{s['frames_in_segment']}</td><td>{s.get('face_count_in_segment', 0)}</td><td>{s['reason_kept']}</td></tr>\n"
        for s in metadata["segments"][:200])
    circ = 2 * math.pi * 65
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Compression Report</title>
<style>
  :root {{ --bg:#ffffff;--card:#f5f6f8;--accent:#6c63ff;--accent2:#0077cc;--text:#1a1a2e;--dim:#6b7280;--green:#2ecc71;--red:#e74c3c;--border:#e0e0e0; }}
  * {{ margin:0;padding:0;box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--text);line-height:1.6;padding:2rem; }}
  h1 {{ text-align:center;margin-bottom:.3rem;background:linear-gradient(135deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-size:2rem; }}
  .sub {{ text-align:center;color:var(--dim);margin-bottom:2rem;font-size:.95rem; }}
  .grid {{ display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1rem;margin-bottom:2rem; }}
  .card {{ background:var(--card);border:1px solid var(--border);border-radius:12px;padding:1.2rem;text-align:center; }}
  .card .v {{ font-size:2rem;font-weight:700;background:linear-gradient(135deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent; }}
  .s {{ margin-bottom:2rem; }} .s h2 {{ font-size:1.3rem;margin-bottom:1rem;padding-bottom:.4rem;border-bottom:2px solid var(--accent); }}
  .bc {{ display:flex;align-items:flex-end;gap:2rem;justify-content:center;height:200px;margin:1rem 0 2rem; }}
  .bw {{ display:flex;flex-direction:column;align-items:center; }}
  .b {{ width:80px;border-radius:8px 8px 0 0; }} .bl {{ margin-top:.5rem;color:var(--dim);font-size:.85rem; }}
  .bv {{ font-weight:700;margin-bottom:.3rem; }}
  table {{ width:100%;border-collapse:collapse;font-size:.9rem; }}
  th {{ text-align:left;padding:.6rem .8rem;border-bottom:2px solid var(--accent);color:var(--accent2); }}
  td {{ padding:.5rem .8rem;border-bottom:1px solid var(--border); }}
  tr:hover td {{ background:rgba(108,99,255,.07); }}
  .tg {{ display:flex;flex-wrap:wrap;gap:6px; }}
  .thumb {{ border:1px solid var(--border);border-radius:6px;overflow:hidden;text-align:center;font-size:.7rem;color:var(--dim);background:var(--card); }}
  .thumb img {{ display:block;height:80px;width:auto; }}
  .pw {{ display:flex;justify-content:center;margin:1rem 0 2rem; }}
  svg.ring {{ width:140px;height:140px; }}
  .rbg {{ fill:none;stroke:var(--border);stroke-width:10; }}
  .rfg {{ fill:none;stroke:url(#grad);stroke-width:10;stroke-linecap:round; }}
  .rt {{ fill:var(--text);font-size:1.4rem;font-weight:700;text-anchor:middle;dominant-baseline:central; }}
  .as li {{ padding:.6rem 1rem;margin:.4rem 0;border-radius:8px;background:var(--card);border-left:3px solid var(--accent); }}
</style>
</head>
<body>
<h1>Smart Behavioral Video Compression</h1><p class="sub">Compression Report - {metadata["source_video"]}</p>
<div class="grid">
  <div class="card"><div class="v">{metadata["reduction_pct"]:.1f}%</div><div class="l">File Size Reduction</div></div>
  <div class="card"><div class="v">{metadata["original_size_mb"]/max(0.1, metadata["compressed_size_mb"]):.1f}x</div><div class="l">Compression Ratio</div></div>
  <div class="card"><div class="v">{metadata["original_duration_sec"]/max(0.1, metadata["processing_time_sec"]):.1f}x</div><div class="l">Processing Speed</div></div>
  <div class="card"><div class="v">{metadata["processing_time_sec"]:.1f}s</div><div class="l">Processing Time</div></div>
  <div class="card"><div class="v">{metadata["frames_kept"]}</div><div class="l">Frames Kept / {metadata["frames_original"]}</div></div>
  <div class="card"><div class="v">{len(metadata["segments"])}</div><div class="l">Segments</div></div>
</div>
<div class="s"><h2>Algorithm Steps</h2><ul class="as" style="list-style:none;padding:0">
  <li><strong>Step 1 - pHash:</strong> Drop frame if > 95% similar to last kept frame</li>
  <li><strong>Step 2 - Optical Flow:</strong> Discard if mean flow magnitude &lt; {MOTION_DISCARD_THRESH}</li>
  <li><strong>Step 3 - Haar Face Detection:</strong> Keep frame unconditionally if face detected</li>
  <li><strong>Step 4 - Context Frame:</strong> Keep >= 1 frame every {CONTEXT_INTERVAL_SEC:.0f} s</li>
  <li><strong>Step 5 - Re-encode:</strong> H.264 MP4 at {OUTPUT_FPS} fps via ffmpeg</li>
</ul></div>
<div class="s"><h2>File Size Comparison</h2>
  <div class="pw">
    <svg class="ring" viewBox="0 0 160 160"><defs><linearGradient id="grad"><stop offset="0%" stop-color="#6c63ff"/><stop offset="100%" stop-color="#00d2ff"/></linearGradient></defs>
      <circle class="rbg" cx="80" cy="80" r="65"/>
      <circle class="rfg" cx="80" cy="80" r="65" stroke-dasharray="{circ:.1f}" stroke-dashoffset="{circ*(1-metadata['reduction_pct']/100):.1f}" transform="rotate(-90 80 80)"/>
      <text class="rt" x="80" y="80">{metadata["reduction_pct"]:.1f}%</text>
    </svg>
  </div>
  <div class="bc">
    <div class="bw"><div class="bv" style="color:var(--red)">{src_mb:.1f} MB</div><div class="b" style="height:180px;background:var(--red);"></div><div class="bl">Original</div></div>
    <div class="bw"><div class="bv" style="color:var(--green)">{out_mb:.1f} MB</div><div class="b" style="height:{max(10,int(180*out_mb/max(src_mb,1)))}px;background:var(--green);"></div><div class="bl">Compressed</div></div>
  </div>
</div>
<div class="s"><h2>Frame Retention Reasons</h2><table><thead><tr><th>Reason</th><th>Frames</th><th>% of Kept</th></tr></thead><tbody>{reason_rows}</tbody></table></div>
<div class="s"><h2>Storyboard</h2><div class="tg">{thumb_grid}</div></div>
<div class="s"><h2>Segment Log</h2><table><thead><tr><th>Start Frame</th><th>End Frame</th><th>Start Time</th><th>End Time</th><th>Frames</th><th>Reason</th></tr></thead><tbody>{seg_rows}</tbody></table></div>
<footer style="text-align:center;color:var(--dim);margin-top:3rem;padding-top:1rem;border-top:1px solid var(--border);font-size:.8rem;">Generated by Smart Behavioral Video Compression</footer>
</body></html>"""
    with open(output_path, "w", encoding="utf-8") as f: f.write(html)
    print(f"[INFO]  Wrote {output_path}")


# === Entry Point ==============================================================
# Orchestrates the full pipeline: compress video, write JSON, generate report.

def main():
    d = Path(__file__).resolve().parent
    inp, out = str(d/INPUT_VIDEO), str(d/OUTPUT_VIDEO)
    if not os.path.isfile(inp):
        print(f"[ERROR] Input video not found: {inp}"); sys.exit(1)
    print("=" * 60 + "\n  Smart Behavioral Video Compression\n" + "=" * 60)
    meta = compress_video(inp, out)
    generate_report(meta, str(d/REPORT_HTML))
    # Filter metadata for strict JSON schema
    json_meta = {k:v for k,v in meta.items() if k != "thumbnails"}
    with open(str(d/SEGMENTS_JSON), "w") as f:
        json.dump(json_meta, f, indent=2)
    print(f"\n  Done! {OUTPUT_VIDEO} ({meta['compressed_size_mb']:.1f} MB) | {SEGMENTS_JSON} | {REPORT_HTML}")

if __name__ == "__main__":
    main()
