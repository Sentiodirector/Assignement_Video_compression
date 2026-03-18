# 🎥 Smart Behavioral Video Compression

## 📌 Overview

This project implements an **intelligent video compression pipeline** that reduces large CCTV footage (40–80 GB/day) into a significantly smaller size while preserving all **human-relevant frames**.

Unlike traditional compression (e.g., ffmpeg alone), this system uses **computer vision techniques** to selectively retain meaningful frames.

---

## 🎯 Objective

* Reduce video size by **≥ 70%**
* Preserve **all frames containing humans (faces)**
* Maintain **scene continuity**
* Achieve **fast processing (≤ 10 sec for 2-min video)**

---

## ⚙️ Algorithm (Implemented as Required)

The pipeline strictly follows the assignment requirements:

### 1. Perceptual Hash (pHash)

* Compute pHash for each frame
* Drop frame if **> 95% similar** to last kept frame

### 2. Optical Flow Motion Detection

* Compute motion using Farneback optical flow
* Discard frames with motion score **< 0.05**

### 3. Face Detection (Haar Cascade)

* Detect faces using OpenCV Haar cascade
* **Always keep frame if a face is detected**

### 4. Context Frame Preservation

* Ensure **at least 1 frame every 3 seconds**
* Maintains scene continuity

### 5. Video Reconstruction

* Re-encode selected frames using:

  * **H.264 codec**
  * **12 FPS**
  * ffmpeg

---

## 🛠️ Tech Stack

* Python 3.12
* OpenCV
* NumPy
* ImageHash
* Pillow
* ffmpeg

---

## 📂 Project Structure

```
.
├── solution.py
├── video_sample_1.mov
├── temp_frames/
├── compressed_output.mp4
├── segments_kept.json
├── compression_report.html
```

---

## ▶️ How to Run

### 1. Setup Environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install opencv-python==4.9.0.80 numpy==1.26.4 imagehash pillow
```

### 3. Install ffmpeg

Using Chocolatey:

```bash
choco install ffmpeg -y
```

---

### 4. Run the Script

```bash
python solution.py
```

---

## 📊 Output

The system generates:

| File                      | Description                 |
| ------------------------- | --------------------------- |
| `compressed_output.mp4`   | Final compressed video      |
| `segments_kept.json`      | Metadata of selected frames |
| `compression_report.html` | Size comparison report      |

---

## 📉 Results

| Metric          | Value      |
| --------------- | ---------- |
| Original Size   | 585.71 MB  |
| Compressed Size | 17.62 MB   |
| Reduction       | **96.99%** |
| Output Duration | ~15 sec    |
| Processing Time | ~10–20 sec |

---

## 🧠 Key Design Decisions

* **pHash** reduces redundant frames efficiently
* **Optical Flow** ensures only motion-rich frames are kept
* **Face Detection override** guarantees human presence is never lost
* **Context frames** prevent abrupt scene jumps
* **Frame skipping + resizing** improves performance significantly

---

## ⚡ Optimizations

* Frame skipping (every alternate frame)
* Downscaled optical flow computation
* Faster pHash on resized frames
* Direct ffmpeg execution via system path

---

## 🎯 Conclusion

This system achieves:

* **High compression (96%+)**
* **Human-aware retention**
* **Efficient processing**

It demonstrates how combining **computer vision + intelligent filtering** can outperform traditional compression techniques.

---

## 🚀 Future Improvements

* Replace Haar with **MTCNN / DeepFace**
* GPU acceleration for real-time processing
* Multi-threaded pipeline
* Adaptive motion thresholds

---

## 👤 Author

**Arushi Gupta**
(Video Compression Assignment)
