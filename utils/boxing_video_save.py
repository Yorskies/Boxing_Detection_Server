"""
Boxing Video Saver
===================
Merender video anotasi dengan overlay skeleton 33-titik MediaPipe
dan panel prediksi jenis pukulan tinju secara real-time.
"""

import os
import cv2
import uuid
import numpy as np
import mediapipe as mp

from services.boxing_preprocessing import POSE_MODEL_PATH

# Koneksi skeleton MediaPipe Pose (33 landmarks)
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20),
    (16, 22), (18, 20), (11, 23), (12, 24),
    (23, 24), (23, 25), (24, 26), (25, 27),
    (26, 28), (27, 29), (28, 30), (29, 31),
    (30, 32), (27, 31), (28, 32),
]

# Warna BGR per kelas pukulan
CLASS_COLORS_BGR = {
    'Hook':      (60, 76, 231),
    'Jab':       (219, 152, 52),
    'Straight':  (113, 204, 46),
    'Uppercut':  (18, 156, 243),
}

CLASSES = ['Hook', 'Jab', 'Straight', 'Uppercut']


def save_boxing_annotated_video(video_path, peak_results=None,
                                 output_dir="static/videos_boxing"):
    """
    Merender video tinju dengan overlay pose skeleton dan anotasi peak frame.

    Args:
        video_path: str – path ke video asli
        peak_results: list of dict – hasil peak dari inferensi
                      [{index, label, confidence, score, feedback}, ...]
        output_dir: str – direktori output

    Returns:
        str: path relatif ke video hasil render, atau None jika gagal
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Tidak dapat membuka video untuk rendering.")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Baca semua frame
    bgr_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        bgr_frames.append(frame)
    cap.release()

    if not bgr_frames:
        print("❌ Tidak ada frame valid dalam video.")
        return None

    # Buat set index peak frame untuk highlight
    peak_indices = set()
    peak_info = {}
    if peak_results:
        for p in peak_results:
            idx = p.get("index", -1)
            peak_indices.add(idx)
            peak_info[idx] = p

    # Ekstraksi raw landmark untuk overlay visual
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    model_path = os.path.abspath(POSE_MODEL_PATH)
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    raw_landmarks = []
    with PoseLandmarker.create_from_options(options) as landmarker:
        ts_ms = 0
        for bgr_frame in bgr_frames:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, ts_ms)
            ts_ms += int(1000 / fps)

            frame_lms = []
            if result.pose_landmarks:
                for lm in result.pose_landmarks[0]:
                    px = int(lm.x * width)
                    py = int(lm.y * height)
                    vis = lm.visibility if lm.visibility is not None else 0.0
                    frame_lms.append((px, py, vis))
            raw_landmarks.append(frame_lms)

    # Render video dengan anotasi
    video_filename = f"{uuid.uuid4().hex}_boxing.mp4"
    video_output_path = os.path.join(output_dir, video_filename)

    # Gunakan avc1 (H.264) agar kompatibel dimainkan di Android/iOS (Flutter video_player)
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    writer = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))

    # Variabel untuk menahan tampilan overlay agar tidak sekadar numpang lewat 1 frame
    active_peak_info = None
    peak_display_counter = 0
    display_duration = int(fps * 1.5)  # Tampilkan selama 1.5 detik

    for fidx, bgr_frame in enumerate(bgr_frames):
        canvas = bgr_frame.copy()

        # ── Gambar skeleton ────────────────────────────────────────────
        if fidx < len(raw_landmarks) and raw_landmarks[fidx]:
            lms = raw_landmarks[fidx]

            # Tentukan warna skeleton (hijau normal, kuning di peak)
            is_peak = fidx in peak_indices
            skeleton_color = (0, 255, 255) if not is_peak else (0, 165, 255)
            joint_color = (0, 255, 0) if not is_peak else (0, 0, 255)

            # Gambar koneksi
            for (a, b) in POSE_CONNECTIONS:
                if a < len(lms) and b < len(lms):
                    if lms[a][2] > 0.3 and lms[b][2] > 0.3:
                        cv2.line(canvas, (lms[a][0], lms[a][1]),
                                 (lms[b][0], lms[b][1]),
                                 skeleton_color, 2, cv2.LINE_AA)

            # Gambar joints
            for (px, py, vis) in lms:
                if vis > 0.3:
                    cv2.circle(canvas, (px, py), 5, joint_color, -1, cv2.LINE_AA)

        # ── Overlay peak info ─────────────────────────────────────────
        # Jika menemukan frame peak, perbarui active_peak dan reset counter
        if fidx in peak_info:
            active_peak_info = peak_info[fidx]
            peak_display_counter = display_duration

        # Tampilkan overlay jika counter masih berjalan
        if active_peak_info and peak_display_counter > 0:
            info = active_peak_info
            label = info.get("label", "?")
            conf = info.get("confidence", 0)
            score = info.get("score", 0)
            color = CLASS_COLORS_BGR.get(label, (255, 255, 255))

            # Panel semi-transparan di atas
            overlay = canvas.copy()
            panel_h = 90
            cv2.rectangle(overlay, (0, 0), (width, panel_h), (20, 20, 30), -1)
            cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)

            # Teks prediksi
            cv2.putText(canvas, f"PEAK: {label}", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)
            cv2.putText(canvas, f"Conf: {conf*100:.1f}%  |  Score: {score:.1f}",
                        (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (200, 200, 200), 2, cv2.LINE_AA)

            # Border di tepi frame untuk menandai area peak
            cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), color, 4)

            peak_display_counter -= 1

        # Frame counter
        cv2.putText(canvas, f"Frame {fidx + 1}/{len(bgr_frames)}",
                    (15, height - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (180, 180, 180), 1, cv2.LINE_AA)

        writer.write(canvas)

    writer.release()

    if os.path.exists(video_output_path):
        return video_output_path
    return None
