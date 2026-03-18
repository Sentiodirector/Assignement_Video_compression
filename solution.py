import cv2
import numpy as np
import os
import json
from PIL import Image
import imagehash
import subprocess
import time

# ---------------- CONFIG ----------------
VIDEO_PATH = "video_sample_1.mov"
OUTPUT_VIDEO = "compressed_output.mp4"
FRAME_DIR = "temp_frames"
JSON_OUTPUT = "segments_kept.json"

PHASH_THRESHOLD = 5
MOTION_THRESHOLD = 0.05
CONTEXT_INTERVAL = 3
OUTPUT_FPS = 12

FFMPEG_PATH = "C:/ProgramData/chocolatey/bin/ffmpeg.exe"

# ----------------------------------------

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def compute_phash_fast(frame):
    small = cv2.resize(frame, (64, 64))
    img = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    return imagehash.phash(img)

def optical_flow_fast(prev_gray, curr_gray):
    prev_small = cv2.resize(prev_gray, (320, 240))
    curr_small = cv2.resize(curr_gray, (320, 240))

    flow = cv2.calcOpticalFlowFarneback(
        prev_small, curr_small,
        None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return np.mean(mag)

def detect_face(gray, face_cascade):
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    return len(faces) > 0

def process_video():
    ensure_dir(FRAME_DIR)

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    prev_gray = None
    last_phash = None
    last_context_time = -CONTEXT_INTERVAL

    frame_idx = 0
    saved_idx = 0

    segments = []

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ⚡ Skip alternate frames
        if frame_idx % 2 != 0:
            frame_idx += 1
            continue

        timestamp = frame_idx / fps
        keep = False

        # Step 1: pHash
        curr_hash = compute_phash_fast(frame)
        if last_phash is not None:
            if abs(curr_hash - last_phash) <= PHASH_THRESHOLD:
                frame_idx += 1
                continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Step 2: Optical Flow
        motion_score = 1
        if prev_gray is not None:
            motion_score = optical_flow_fast(prev_gray, gray)

        # Step 3: Face detection
        has_face = detect_face(gray, face_cascade)

        # Step 4: Context frame
        if timestamp - last_context_time >= CONTEXT_INTERVAL:
            keep = True
            last_context_time = timestamp

        # Decision logic
        if has_face:
            keep = True
        elif motion_score >= MOTION_THRESHOLD:
            keep = True

        if keep:
            filename = f"{FRAME_DIR}/frame_{saved_idx:05d}.jpg"
            cv2.imwrite(filename, frame)

            segments.append({
                "frame_index": frame_idx,
                "timestamp": round(timestamp, 2),
                "motion_score": float(motion_score),
                "face_detected": has_face
            })

            last_phash = curr_hash
            saved_idx += 1

        prev_gray = gray
        frame_idx += 1

    cap.release()

    print(f"Frames kept: {saved_idx}")
    print(f"Processing time: {time.time() - start_time:.2f}s")

    return segments


def create_video():
    cmd = [
        FFMPEG_PATH,
        "-y",
        "-framerate", str(OUTPUT_FPS),
        "-i", f"{FRAME_DIR}/frame_%05d.jpg",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        OUTPUT_VIDEO
    ]
    subprocess.run(cmd)


def save_json(segments):
    with open(JSON_OUTPUT, "w") as f:
        json.dump(segments, f, indent=4)


def create_html_report(original_size, compressed_size):
    html = f"""
    <html>
    <body>
    <h1>Compression Report</h1>
    <p>Original Size: {original_size:.2f} MB</p>
    <p>Compressed Size: {compressed_size:.2f} MB</p>
    <p>Reduction: {100*(1 - compressed_size/original_size):.2f}%</p>
    </body>
    </html>
    """
    with open("compression_report.html", "w") as f:
        f.write(html)


def get_file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


if __name__ == "__main__":
    segments = process_video()

    create_video()
    save_json(segments)

    original_size = get_file_size_mb(VIDEO_PATH)
    compressed_size = get_file_size_mb(OUTPUT_VIDEO)

    create_html_report(original_size, compressed_size)

    print("Done!")