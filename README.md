# Smart Behavioral Video Compression

## Overview

This repository contains a solution for compressing CCTV-style video footage by removing redundant and low-information frames while preserving important behavioral content such as motion and human presence.

The primary goal is to reduce video size and upload time without losing meaningful events, making it suitable for surveillance and bandwidth-constrained environments.

---

## Problem Statement

CCTV and surveillance videos are typically long and contain large durations of static or redundant content. Uploading such videos is time-consuming and inefficient.

The objective is to design a system that:

* Reduces video size significantly
* Preserves important frames containing motion or human activity
* Maintains temporal continuity
* Generates a compressed output video and supporting metadata

---

## Provided Template

The repository includes a file:

* `template.py` (or `solution.py`)

This file contains:

* Predefined function signatures
* Required configuration parameters
* A complete processing pipeline structure
* Clearly marked **TODO sections** where implementation is required

### Important Instructions

* Do not rename any functions
* Do not modify the existing schema or structure
* Implement logic only inside the marked TODO blocks

---

## Core Components to Implement

The following functions are expected to be completed:

* Perceptual hashing for duplicate detection
* Frame similarity computation
* Motion detection using optical flow
* Face detection using Haar cascades
* Frame selection logic based on defined criteria
* Video writing using OpenCV and FFmpeg
* HTML report generation

All these components are already defined in the template and must be completed in-place.

---

## Deliverables

Your submission must include:

1. **Completed Python File**

   * `solution.py` with all TODO sections implemented

2. **Compressed Output Video**

   * `compressed_output.mp4`

3. **Segment Metadata**

   * `segments_kept.json` containing frame and segment details

4. **Compression Report**

   * `compression_report.html` with visual and statistical summary

---

## Constraints

* Do not modify function names or signatures
* Do not change input/output file names
* Maintain compatibility with the provided pipeline
* Ensure the script runs using:

  ```
  python solution.py
  ```
* The HTML report must be self-contained (no external dependencies)
* Use only the specified libraries and tools

---

## Approach Summary

The system processes video frame-by-frame and applies the following logic:

1. Remove near-duplicate frames using perceptual hashing
2. Retain frames with significant motion
3. Retain frames with detected faces
4. Periodically retain frames for context
5. Discard static and redundant frames

The selected frames are then recombined into a compressed video.

---

## Requirements

* Python 3.8+
* OpenCV
* NumPy
* Pillow
* ImageHash
* FFmpeg

---

## Execution

Run the following command:

```
python solution.py
```

---

## Use Case

This solution is designed for:

* CCTV footage compression
* Faster video uploads
* Efficient storage of long-duration recordings
* Preprocessing for surveillance analytics


