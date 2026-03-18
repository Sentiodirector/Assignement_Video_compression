# Smart Behavioral Video Compression

## Summary

This project reduces CCTV video size while preserving behaviorally important content.

Pipeline used in solution.py:

1. Perceptual hash (pHash): drop near-duplicate frames with similarity > 0.95.
2. Optical flow motion score: mark very low-motion frames as discard candidates.
3. Haar face detection override: keep frame if a face is detected.
4. Motion override: keep if motion is above threshold.
5. Context rule: force-keep one frame every 3 seconds.

Kept frames are re-encoded to H.264 MP4 at 12 fps.

## Run

Requirements:

- Python 3.9+
- ffmpeg available on PATH, or imageio-ffmpeg installed (already included in requirements)

Install and run:

1. pip install -r requirements.txt
2. python solution.py

Input auto-detection order:

1. video_sample_1.mov
2. video_sample_1.mp4
3. video_sample_1.avi

## Output Files

Running solution.py generates:

1. compressed_output.mp4
2. compression_report.html
3. segments_kept.json

## Download Video Artifacts From GitHub

For large media files in GitHub UI:

1. Open compressed_output.mp4 or demo.mp4 in the repository.
2. Click View raw.
3. Save/download from the opened raw file page.

## Notes

- compression_report.html is fully offline (no CDN dependency).
- segments_kept.json includes summary stats and segment-level metadata for integration.
- Motion thresholds are auto-calibrated from the first 30 seconds when possible.
