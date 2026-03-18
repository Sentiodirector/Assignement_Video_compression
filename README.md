# Smart Behavioral Video Compression

An intelligent, high-performance video compression pipeline designed to reduce huge volumes of raw CCTV footage by >= 70% while ensuring frames containing visible human faces are preserved with high recall.

## The Problem
Real-world deployments can produce 40-80 GB of raw CCTV footage per day across multiple cameras. Uploading this over limited network bandwidth takes 6-12 hours. We need intelligent compression that drops empty or static frames rather than blind uniform compression (like basic `ffmpeg`), ensuring we never lose human presence.

## Approach & Algorithm
The algorithm is implemented as a **hierarchical decision system** where face detection strictly overrides all other checks (motion and similarity) to ensure no human presence is ever lost. Motion and pHash are only applied as fallbacks in the absence of detected faces.

**Priority Order:**
1. **Face Detection (Highest Priority)**: Frames are evaluated for faces via Haar cascades on every analyzed frame. If a face is detected, the frame is kept **unconditionally**, regardless of motion or similarity. This ensures stationary subjects are never dropped.
2. **Motion Detection (Optical Flow)**: If no face is found, the frame is evaluated for motion using a Farneback optical flow threshold of 0.05. A fast pixel-difference pre-filter is used to skip processing only on truly frozen frames.
3. **Perceptual Hash (pHash)**: If the scene is empty and static, we verify structural changes. If the frame is > 95% similar to the last kept frame, it is dropped to avoid redundancy.
4. **Context Frames**: Regardless of the above, at least one frame is forced to be kept every 3 seconds to ensure scene continuity for the reviewer.

## Performance Engineering
To achieve the target **>= 4x real-time processing speed** (processing a 2-minute video in ~26 seconds), this pipeline introduces several architectural optimizations:

*   **Hierarchical Filtering Strategy**: Fast pixel-difference operations act as a primary gate. Expensive operations like Optical Flow and Haar cascades are executed only when necessary and on downscaled representations.
*   **Resolution Downscaling**: The input video is immediately downscaled to 720p output resolution upon decode, reducing the data piped to `ffmpeg` by roughly 5x compared to 4K/2K sources.
*   **Decoupled Analysis Stride (`PROCESS_SCALE`)**: Analysis operations are performed on heavily downscaled grayscale representations (15% scale) to maintain accuracy while slashing CPU cycles.
*   **Zero-Copy Frame Grabbing**: The `cap.grab()` and `cap.retrieve()` separation ensures frames targeted for skipping are never fully decoded into memory.
*   **Direct Pipe to FFmpeg**: Kept frames are piped directly to an `ffmpeg` subprocess in `rawvideo` format, bypassing slow intermediate file writes.

Tested against `video_sample_1.mov` (122.5s duration, 2992x1564 raw resolution).

| Metric | Target | Achieved | Status |
| :--- | :--- | :--- | :--- |
| **File Size Reduction** | >= 70% | **97.5%** (15.3 MB) | Pass |
| **Processing Speed** | >= 4x real-time | **4.7x real-time** (26.2s) | Pass |
| **Data Reduction** | N/A | 614.2 MB → 15.3 MB | - |
| **Frames Kept** | N/A | 625 / 7169 (8.7%) | - |

> **Note on Temporal Compression**: The output video is temporally compressed (via frame subsampling and behavioral filtering), prioritizing semantic human presence and motion over real-time background continuity.

## Deliverables included
1.  `solution.py`: The highly optimized core compression script.
2.  `compressed_output.mp4`: The resulting H.264 video.
3.  `compression_report.html`: An offline HTML report detailing retention reasons and storyboard.
4.  `segments_kept.json`: JSON payload conforming strictly to the Sentio Mind integration schema. This can be directly consumed by `extract_intelligent_frames()` in the main pipeline without modification.
5.  `demo.mp4`: Screen recording demonstrating the execution and final deliverables.

## Installation & Dependencies
Requires Python 3.9+.

```bash
pip install opencv-python==4.9.0 numpy==1.26.4 Pillow==10.3.0 imagehash==4.3.1 imageio-ffmpeg \
            face_recognition==1.3.0 mediapipe==0.10.14 deepface==0.0.93 mtcnn==0.1.1 \
            scikit-image==0.22.0
```

## Usage
```bash
python solution.py
```
