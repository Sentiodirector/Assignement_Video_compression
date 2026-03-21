# Smart Behavioral Video Compression

## Problem Statement

Video footage, especially from CCTV and surveillance systems, is often large in size and takes significant time to upload, transfer, and store. This creates challenges in real-time monitoring systems, cloud uploads, and bandwidth-constrained environments.

The objective of this project is to reduce video size while preserving important behavioral information such as human presence and motion. The system is designed specifically for surveillance-style video (e.g., CCTV), where long periods of inactivity can be removed without losing meaningful content.

---

## Approach

The solution applies a frame-level filtering pipeline to selectively retain only important frames:

1. **Perceptual Hashing (pHash)**
   Identifies and removes near-duplicate frames to eliminate redundancy.

2. **Motion Detection (Optical Flow)**
   Measures movement between consecutive frames and retains frames with significant motion.

3. **Face Detection (Haar Cascade)**
   Ensures frames containing human presence are always preserved.

4. **Context Preservation**
   Periodically retains frames to maintain continuity in the video timeline.

After filtering, the retained frames are recombined and encoded into a compressed video using FFmpeg.

---

## Key Features

* Reduces video size by removing redundant and static frames
* Preserves important events such as motion and human activity
* Maintains temporal continuity through periodic frame retention
* Generates a compressed video in H.264 format
* Produces a JSON file describing retained segments
* Generates an HTML report summarizing compression results

---

## Project Structure

```
.
├── solution.py
├── video_sample_1.mov
├── compressed_output.mp4
├── segments_kept.json
├── compression_report.html
└── README.md
```

---

## Requirements

* Python 3.8+
* OpenCV
* NumPy
* Pillow
* ImageHash
* FFmpeg

Install dependencies:

```
pip install opencv-python numpy pillow imagehash
```

Install FFmpeg:

```
sudo apt install ffmpeg
```

---

## How to Run

```
python solution.py
```

---

## Output

* Compressed video: `compressed_output.mp4`
* Segment metadata: `segments_kept.json`
* Compression report: `compression_report.html`

---

## Evaluation Metrics

* Original vs compressed file size
* Compression percentage
* Frame reduction
* Processing time
* Segment-wise analysis

---

## Use Case

This system is particularly useful for:

* CCTV and surveillance footage optimization
* Faster video uploads in low-bandwidth environments
* Efficient storage of long-duration recordings
* Pre-processing for video analytics pipelines

---

## Author

Gaurav Tripathi
230414
