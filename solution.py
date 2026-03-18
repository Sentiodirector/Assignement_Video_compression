import cv2
import numpy as np
import time
import json
import os

INPUT_VIDEO = "video_sample_1.mov"
OUTPUT_VIDEO = "compressed_output.mp4"
HTML_REPORT = "compression_report.html"
SEGMENTS_JSON = "segments_kept.json"

FRAME_SKIP = 5          
PHASH_THRESHOLD = 12
CONTEXT_FRAMES = 3
OUTPUT_FPS = 8          
RESIZE_WIDTH = 320       
RESIZE_HEIGHT = 240

def compute_phash(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32))
    dct = cv2.dct(np.float32(small))
    dct_low = dct[:8, :8]
    avg = dct_low.mean()
    return dct_low > avg

def phash_diff(h1, h2):
    return np.sum(h1 != h2)

def main():
    start_time = time.time()
    print("🚀 Compression started...")

    cap = cv2.VideoCapture(INPUT_VIDEO)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    out = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*'mp4v'),
        OUTPUT_FPS,
        (width, height)
    )

    prev_hash = None
    keep_flags = [False] * total_frames
    frame_idx = 0

    print("⏳ Processing...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_SKIP != 0:
            frame_idx += 1
            continue

        keep = False

        small_frame = cv2.resize(frame, (RESIZE_WIDTH, RESIZE_HEIGHT))

        curr_hash = compute_phash(small_frame)
        if prev_hash is not None:
            if phash_diff(prev_hash, curr_hash) > PHASH_THRESHOLD:
                keep = True
        prev_hash = curr_hash

        gray_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray_small, 1.1, 4)
        if len(faces) > 0:
            keep = True

        if keep:
            keep_flags[frame_idx] = True

        progress = (frame_idx / total_frames) * 100
        print(f"⏳ {progress:.1f}% done", end="\r")

        frame_idx += 1

    cap.release()

    final_keep = keep_flags[:]
    for i in range(total_frames):
        if keep_flags[i]:
            for j in range(max(0, i - CONTEXT_FRAMES),
                           min(total_frames, i + CONTEXT_FRAMES)):
                final_keep[j] = True

    cap = cv2.VideoCapture(INPUT_VIDEO)
    frame_idx = 0
    kept_frames = 0
    print("\n🎬 Writing compressed video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if final_keep[frame_idx]:
            out.write(frame)
            kept_frames += 1

        frame_idx += 1

    cap.release()
    out.release()

    segments = []
    start = None
    for i, val in enumerate(final_keep):
        if val and start is None:
            start = i
        elif not val and start is not None:
            segments.append([start, i])
            start = None
    if start is not None:
        segments.append([start, total_frames])

    with open(SEGMENTS_JSON, "w") as f:
        json.dump(segments, f)

    original_size = os.path.getsize(INPUT_VIDEO) / (1024 * 1024)
    output_size = os.path.getsize(OUTPUT_VIDEO) / (1024 * 1024)
    reduction = ((original_size - output_size) / original_size) * 100
    total_time = time.time() - start_time

    html = f"""
    <html>
    <head>
        <title>Video Compression Report</title>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background-color: #f4f4f9;
                color: #333;
                margin: 0;
                padding: 20px;
            }}
            h1 {{
                color: #4CAF50;
                text-align: center;
            }}
            .report-container {{
                max-width: 600px;
                margin: 0 auto;
                background-color: #fff;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.1);
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
            }}
            th, td {{
                padding: 12px;
                text-align: left;
            }}
            th {{
                background-color: #4CAF50;
                color: white;
            }}
            tr:nth-child(even) {{
                background-color: #f2f2f2;
            }}
            p {{
                font-size: 1rem;
            }}
        </style>
    </head>
    <body>
        <div class="report-container">
            <h1>🎬 Video Compression Report</h1>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                </tr>
                <tr>
                    <td>Original Size</td>
                    <td>{original_size:.2f} MB</td>
                </tr>
                <tr>
                    <td>Compressed Size</td>
                    <td>{output_size:.2f} MB</td>
                </tr>
                <tr>
                    <td>Size Reduction</td>
                    <td>{reduction:.2f}%</td>
                </tr>
                <tr>
                    <td>Total Time</td>
                    <td>{total_time:.2f} sec</td>
                </tr>
                <tr>
                    <td>Frames Kept</td>
                    <td>{kept_frames}</td>
                </tr>
            </table>
            <p>Segments saved to <strong>{SEGMENTS_JSON}</strong></p>
        </div>
    </body>
    </html>
    """
    with open(HTML_REPORT, "w", encoding="utf-8") as f:
        f.write(html)

    print("\n📉 Reduction: {:.2f}%".format(reduction))
    print("⏱ Total Time: {:.2f} sec".format(total_time))
    print("📄 HTML report generated:", HTML_REPORT)

if __name__ == "__main__":
    main()