import cv2
import numpy as np
import json
import subprocess
import os
import time
from PIL import Image
import imagehash

# input and output file paths
INPUT_VIDEO = "video_sample_1.mov"
OUTPUT_VIDEO = "compressed_output.mp4"
SEGMENTS_JSON = "segments_kept.json"
REPORT_HTML = "compression_report.html"

# these thresholds took some tuning to get right
PHASH_THRESHOLD = 0.95
FLOW_THRESHOLD = 0.05
CONTEXT_INTERVAL = 3.0
OUTPUT_FPS = 12

# loading the haar cascade for face detection
haar = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def compute_phash(frame):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return imagehash.phash(img)


def frames_too_similar(h1, h2):
    total_bits = len(h1.hash) ** 2
    diff = h1 - h2
    sim = 1 - diff / total_bits
    return sim > PHASH_THRESHOLD


def get_motion_score(prev, curr):
    # farneback optical flow to measure how much changed
    flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(np.mean(mag))


def face_in_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found = haar.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
    return len(found) > 0


def extract_intelligent_frames(input_path=INPUT_VIDEO):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("could not open video file")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps

    my_frames = []
    frame_log = []

    prev_gray = None
    last_hash = None
    last_saved_ts = -CONTEXT_INTERVAL

    start = time.time()
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ts = idx / fps

        # skip if too similar to last kept frame
        curr_hash = compute_phash(frame)
        if last_hash is not None and frames_too_similar(last_hash, curr_hash):
            idx += 1
            prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            continue

        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            score = get_motion_score(prev_gray, curr_gray)

            if score < FLOW_THRESHOLD:
                # low motion - only keep if face detected or context needed
                if not face_in_frame(frame):
                    if ts - last_saved_ts < CONTEXT_INTERVAL:
                        prev_gray = curr_gray
                        idx += 1
                        continue
                    else:
                        reason = "context"
                else:
                    reason = "face"
            else:
                reason = "motion"
        else:
            reason = "first_frame"

        last_hash = curr_hash
        last_saved_ts = ts
        my_frames.append(frame)
        frame_log.append({
            "frame_index": idx,
            "timestamp_sec": round(ts, 4),
            "reason": reason
        })

        prev_gray = curr_gray
        idx += 1

    cap.release()

    elapsed = time.time() - start
    print("frames kept:", len(my_frames), "out of", total)
    print("time taken:", round(elapsed, 1), "seconds")
    print("speedup:", round(duration / elapsed, 1), "x realtime")

    return my_frames, frame_log, fps, total, duration


def write_video_ffmpeg(frames, output_path=OUTPUT_VIDEO, fps=OUTPUT_FPS):
    h, w = frames[0].shape[:2]
    tmp = "_tmp_raw.mp4"

    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()

    # re encode using ffmpeg with h264
    cmd = [
        "ffmpeg", "-y", "-i", tmp,
        "-vcodec", "libx264", "-crf", "28",
        "-preset", "fast", "-pix_fmt", "yuv420p",
        output_path
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(tmp)
    print("compressed video saved to", output_path)


def generate_report(frame_log, total, duration, orig_mb, comp_mb):
    kept = len(frame_log)
    reduction = (1 - comp_mb / orig_mb) * 100

    reason_counts = {}
    for f in frame_log:
        r = f["reason"]
        reason_counts[r] = reason_counts.get(r, 0) + 1

    table_rows = ""
    for f in frame_log[:200]:
        table_rows += f"<tr><td>{f['frame_index']}</td><td>{f['timestamp_sec']:.2f}s</td><td>{f['reason']}</td></tr>\n"

    reason_bars = ""
    for k, v in reason_counts.items():
        pct = round(v / kept * 100)
        reason_bars += f"<p><b>{k}</b>: {v} frames ({pct}%)</p>\n"

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Video Compression Report</title>
<style>
  body {{ font-family: Arial, sans-serif; padding: 40px; max-width: 900px; margin: auto; }}
  h1 {{ color: #222; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 20px; margin: 20px 0; }}
  .box {{ background: #f0f0f0; padding: 20px; border-radius: 8px; min-width: 140px; }}
  .box h2 {{ margin: 0; font-size: 1.8rem; color: #333; }}
  .box p {{ margin: 5px 0 0; color: #666; font-size: 0.9rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
  th, td {{ border: 1px solid #ccc; padding: 8px; text-align: left; }}
  th {{ background: #333; color: white; }}
  tr:nth-child(even) {{ background: #f9f9f9; }}
</style>
</head>
<body>
<h1>Video Compression Report</h1>

<div class="stats">
  <div class="box"><h2>{orig_mb:.1f} MB</h2><p>Original Size</p></div>
  <div class="box"><h2>{comp_mb:.1f} MB</h2><p>Compressed Size</p></div>
  <div class="box"><h2>{reduction:.1f}%</h2><p>Reduction</p></div>
  <div class="box"><h2>{kept}</h2><p>Frames Kept</p></div>
  <div class="box"><h2>{total}</h2><p>Total Frames</p></div>
  <div class="box"><h2>{duration:.1f}s</h2><p>Duration</p></div>
</div>

<h2>Why Frames Were Kept</h2>
{reason_bars}

<h2>Frame Log (first 200)</h2>
<table>
<tr><th>Frame Index</th><th>Timestamp</th><th>Reason</th></tr>
{table_rows}
</table>
</body>
</html>"""

    with open(REPORT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print("report saved to", REPORT_HTML)


if __name__ == "__main__":
    print("starting compression...")

    my_frames, frame_log, src_fps, total, duration = extract_intelligent_frames(INPUT_VIDEO)

    print("writing compressed video...")
    write_video_ffmpeg(my_frames, OUTPUT_VIDEO, OUTPUT_FPS)

    print("saving segment log...")
    with open(SEGMENTS_JSON, "w") as f:
        json.dump(frame_log, f, indent=2)

    orig_mb = os.path.getsize(INPUT_VIDEO) / 1024**2
    comp_mb = os.path.getsize(OUTPUT_VIDEO) / 1024**2

    generate_report(frame_log, total, duration, orig_mb, comp_mb)

    print("done!", round(orig_mb, 1), "MB ->", round(comp_mb, 1), "MB", round((1 - comp_mb/orig_mb)*100, 1), "% reduction")
