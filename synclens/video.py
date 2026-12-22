import subprocess

import numpy as np


def extract_signals(video_path, model_path, ffmpeg=None):
    """Extract per-frame mouth aperture and audio RMS from a local video."""
    import cv2
    import mediapipe as mp

    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    samples = np.frombuffer(subprocess.run([
        ffmpeg, "-v", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
        "-f", "f32le", "pipe:1"
    ], check=True, capture_output=True).stdout, dtype="<f4")
    capture = cv2.VideoCapture(str(video_path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Could not open constant-frame-rate input video")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=2)
        mouth, audio = [], []
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                index = len(mouth)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                detection = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(index * 1000 / fps))
                gap = np.nan
                if len(detection.face_landmarks) == 1:
                    points = detection.face_landmarks[0]
                    height, width = rgb.shape[:2]
                    def distance(a, b):
                        return np.hypot((points[a].x - points[b].x) * width, (points[a].y - points[b].y) * height)
                    face_width = distance(234, 454)
                    if face_width > 0:
                        gap = distance(13, 14) / face_width
                mouth.append(gap)
                start, end = round(index * 16000 / fps), round((index + 1) * 16000 / fps)
                chunk = samples[start:end]
                audio.append(float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else np.nan)
        return np.asarray(mouth), np.asarray(audio), fps
    finally:
        capture.release()
