import cv2
import numpy as np
import imagehash
from PIL import Image
import json
import subprocess
import os
import time
import sys

class VideoCompressor:
    def __init__(self, input_video, output_video, json_path, report_path):
        self.input_video = input_video
        self.output_video = output_video
        self.json_path = json_path
        self.report_path = report_path
        
        self.cascade_path = "haarcascade_frontalface_default.xml"
        if not os.path.exists(self.cascade_path):
            self.cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            
        self.face_cascade = cv2.CascadeClassifier(self.cascade_path)
        if self.face_cascade.empty():
            raise FileNotFoundError("Haar cascade not loaded! Placed haarcascade_frontalface_default.xml in directory.")

        self.target_fps = 12
        self.process_width = 320 
        self.similarity_threshold = 3 
        self.motion_threshold = 0.05
        self.time_retention_sec = 3.0

    def get_phash(self, gray_frame):
        return imagehash.phash(Image.fromarray(gray_frame))

    def extract_intelligent_frames(self):
        if not os.path.exists(self.input_video):
            print(f"\n❌ ERROR: Original dataset video not found exactly at: {self.input_video}")
            print("❌ PlEASE MOVE 'Class_8_cctv_video_1.mov' inside the 'Dataset_Assignment' folder first!\n")
            sys.exit(1)

        cap = cv2.VideoCapture(self.input_video)
        if not cap.isOpened():
            raise IOError("Cannot open video file! Corrupt or missing permission.")

        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        kept_frames = []
        last_kept_gray_small = None
        last_kept_hash = None
        last_kept_time = -self.time_retention_sec
        
        segments = []
        current_segment = None

        print(f"Loading {total_frames} frames from {self.input_video}... (This may take ~4 minutes. Please be patient!)")
        start_time = time.time()

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            time_now_sec = frame_idx / original_fps
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ratio = self.process_width / gray.shape[1]
            dim = (self.process_width, int(gray.shape[0] * ratio))
            gray_small = cv2.resize(gray, dim)

            keep_frame = False

            if (time_now_sec - last_kept_time) >= self.time_retention_sec:
                keep_frame = True
            else:
                current_hash = self.get_phash(gray_small)
                drop_candidate = False

                if last_kept_hash is not None:
                    if (current_hash - last_kept_hash) <= self.similarity_threshold:
                        drop_candidate = True

                if not drop_candidate and last_kept_gray_small is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        last_kept_gray_small, gray_small, None,
                        0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    if np.mean(mag) < self.motion_threshold:
                        drop_candidate = True

                if drop_candidate:
                    faces = self.face_cascade.detectMultiScale(gray_small, 1.1, 4)
                    if len(faces) > 0:
                        drop_candidate = False

                keep_frame = not drop_candidate

            if keep_frame:
                kept_frames.append(frame_idx)
                last_kept_gray_small = gray_small
                last_kept_hash = self.get_phash(gray_small)
                last_kept_time = time_now_sec

                if current_segment is None:
                    current_segment = {
                        "start_frame": frame_idx,
                        "start_time": time_now_sec,
                        "end_frame": frame_idx,
                        "end_time": time_now_sec
                    }
                else:
                    current_segment["end_frame"] = frame_idx
                    current_segment["end_time"] = time_now_sec
            else:
                if current_segment:
                    segments.append(current_segment)
                    current_segment = None

            if frame_idx % 500 == 0:
                print(f"Computed frames: {frame_idx} / {total_frames}")

            frame_idx += 1

        if current_segment:
            segments.append(current_segment)

        cap.release()

        proc_time = time.time() - start_time
        print(f"\nExtraction complete in {proc_time:.2f} seconds!")

        return kept_frames, segments, total_frames, original_fps, proc_time

    def compile_video(self, kept_frames):
        print("Re-encoding video segments via FFmpeg... This shrinks the size drastically.")

        cap = cv2.VideoCapture(self.input_video)
        temp_dir = "temp_frames"
        os.makedirs(temp_dir, exist_ok=True)

        frame_pattern = os.path.join(temp_dir, "frame_%06d.jpg")

        kept_set = set(kept_frames)
        idx, saved = 0, 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in kept_set:
                cv2.imwrite(frame_pattern % saved, frame)
                saved += 1
            idx += 1
        cap.release()

        ffmpeg_bin = "ffmpeg.exe" if os.path.exists("ffmpeg.exe") else "ffmpeg"
        
        cmd = [
            ffmpeg_bin, "-y",
            "-framerate", str(self.target_fps),
            "-i", frame_pattern,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "28",
            "-pix_fmt", "yuv420p",
            self.output_video
        ]

        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"Error compiling video via {ffmpeg_bin}. Please ensure FFmpeg is downloaded.")

        # cleanup
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

    def generate_json(self, segments):
        with open(self.json_path, "w") as f:
            json.dump({
                "metadata": {"total_segments_kept": len(segments)},
                "segments_kept": segments
            }, f, indent=4)

    def generate_report(self, total_frames, kept_count, fps, proc_time):
        if not os.path.exists(self.output_video):
            comp_size = 0.0
        else:
            comp_size = os.path.getsize(self.output_video) / (1024 * 1024)
            
        orig_size = 600.0
        if os.path.exists(self.input_video):
            orig_size = os.path.getsize(self.input_video) / (1024 * 1024)
            
        reduction = (1 - comp_size / orig_size) * 100 if orig_size > 0 else 0
        kept_ratio = (kept_count / total_frames) * 100 if total_frames > 0 else 0

        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
             <title>Compression Report</title>
             <style>
                 body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #fdfdfd; margin: 40px; color: #333; }}
                 .metrics {{ background: white; padding: 25px; border-radius: 12px; box-shadow: 0 8px 16px rgba(0,0,0,0.1); width: 450px; border: 1px solid #eee; }}
                 h1 {{ font-size: 24px; color: #111; margin-top: 0; }}
                 .stat {{ font-size: 16px; margin: 12px 0; color: #555; display: flex; justify-content: space-between; }}
                 .val {{ font-weight: 600; color: #000; }}
                 .green {{ color: #27ae60; font-size: 20px; font-weight: 800; }}
             </style>
        </head>
        <body>
            <div class="metrics">
                <h1>Smart Compression Report</h1>
                <div class="stat"><span>Original Size:</span> <span class="val">{orig_size:.2f} MB</span></div>
                <div class="stat"><span>Compressed Mp4:</span> <span class="val">{comp_size:.2f} MB</span></div>
                <div class="stat"><span>Storage Reduction:</span> <span class="val green">{reduction:.2f}%</span></div>
                <hr>
                <div class="stat"><span>Frames Processed:</span> <span class="val">{total_frames}</span></div>
                <div class="stat"><span>Frames Kept:</span> <span class="val">{kept_count} ({kept_ratio:.1f}%)</span></div>
                <div class="stat"><span>Processing Time:</span> <span class="val">{proc_time:.1f} sec</span></div>
            </div>
        </body>
        </html>
        """

        with open(self.report_path, "w") as f:
            f.write(html)
        print("Report HTML and Metadata JSON generated.")

    def run(self):
        kept_frames, segments, total_frames, fps, proc_time = self.extract_intelligent_frames()
        self.generate_json(segments)
        self.compile_video(kept_frames)
        self.generate_report(total_frames, len(kept_frames), fps, proc_time)
        print("\nPIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    import sys
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    compressor = VideoCompressor(
        input_video=os.path.join(base_dir, "Dataset_Assignment", "Class_8_cctv_video_1.mov"),
        output_video=os.path.join(base_dir, "compressed_output.mp4"),
        json_path=os.path.join(base_dir, "segments_kept.json"),
        report_path=os.path.join(base_dir, "compression_report.html")
    )
    os.chdir(base_dir)
    compressor.run()
