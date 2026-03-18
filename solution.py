import cv2
import numpy as np
import json
import os
import time
from PIL import Image
import imageio

# install if missing
try:
    from imagehash import phash
except:
    os.system("pip install imagehash")
    from imagehash import phash


# ===============================
# STEP 1–4: FRAME SELECTION
# ===============================
def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error opening video")
        return [], [], 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 24

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    kept_frames = []
    kept_indices = []

    prev_gray = None
    prev_hash = None
    last_context_time = -3.0

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # resize for compression
        frame = cv2.resize(frame, (640, 360))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        current_time = frame_idx / fps
        keep = False

        # ===============================
        # STEP 1: pHash (95% similarity)
        # ===============================
        curr_hash = phash(Image.fromarray(gray))

        if prev_hash is not None:
            if (curr_hash - prev_hash) > 5:  # ~95% similarity threshold
                keep = True
        else:
            keep = True

        # ===============================
        # STEP 2: Optical Flow
        # ===============================
        if prev_gray is not None and not keep:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )
            motion_score = np.mean(np.abs(flow))

            if motion_score > 0.05:
                keep = True

        # ===============================
        # STEP 3: Face Detection
        # ===============================
        if not keep and frame_idx % 10 == 0:
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            if len(faces) > 0:
                keep = True

        # ===============================
        # STEP 4: Context Frame (3 sec)
        # ===============================
        if current_time - last_context_time >= 3.0:
            keep = True
            last_context_time = current_time

        if keep:
            kept_frames.append(frame)
            kept_indices.append(frame_idx)
            prev_hash = curr_hash

        prev_gray = gray
        frame_idx += 1

    cap.release()
    return kept_frames, kept_indices, fps, frame_idx


# ===============================
# STEP 5: FFmpeg Compression
# ===============================
def encode_video(frames, output_path):
    print("Encoding using FFmpeg (via imageio)...")

    writer = imageio.get_writer(
        output_path,
        fps=12,                 # REQUIRED
        codec='libx264',        # H.264
        quality=6               # compression level
    )

    for f in frames:
        writer.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))

    writer.close()


# ===============================
# REPORT
# ===============================
def generate_report(input_file, output_file, total, kept, runtime):
    in_size = os.path.getsize(input_file) / 1024
    out_size = os.path.getsize(output_file) / 1024

    reduction = (1 - out_size / in_size) * 100

    html = f"""
    <html>
    <body style="font-family: Arial; padding:20px;">
        <h2>Compression Report</h2>
        <table border="1" cellpadding="10">
            <tr><td>Original Size</td><td>{in_size:.2f} KB</td></tr>
            <tr><td>Compressed Size</td><td>{out_size:.2f} KB</td></tr>
            <tr style="background: lightgreen;">
                <td><b>Reduction</b></td>
                <td><b>{reduction:.2f}%</b></td>
            </tr>
            <tr><td>Frames Kept</td><td>{kept}/{total}</td></tr>
            <tr><td>Runtime</td><td>{runtime:.2f}s</td></tr>
        </table>
    </body>
    </html>
    """

    with open("compression_report.html", "w") as f:
        f.write(html)

    print(f"\n🔥 Compression Done: {reduction:.2f}% reduction")


# ===============================
# MAIN
# ===============================
if __name__ == "__main__":
    INPUT = "video_sample_1.mp4"
    OUTPUT = "compressed_output.mp4"

    if not os.path.exists(INPUT):
        print("Input file not found")
        exit()

    start = time.time()

    frames, indices, fps, total = extract_frames(INPUT)

    print(f"Kept {len(frames)} / {total} frames")

    encode_video(frames, OUTPUT)

    with open("segments_kept.json", "w") as f:
        json.dump(indices, f, indent=4)

    runtime = time.time() - start

    generate_report(INPUT, OUTPUT, total, len(frames), runtime)