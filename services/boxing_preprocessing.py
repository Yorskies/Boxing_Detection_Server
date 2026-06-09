"""
Boxing Preprocessing Pipeline
==============================
Mengekstrak fitur 144-dimensi dari video tinju menggunakan MediaPipe Pose Landmarker
(Tasks API) untuk diumpankan ke model AttentionBiLSTM.

Pipeline:
  Video → Frame RGB → MediaPipe PoseLandmarker (33 joints × 4 = 132-dim)
        → Normalisasi Spasial (mid-hip center + shoulder scaling)
        → Engineered Features (+12 fitur kinetik)
        → Padding/Truncation (30 frame)
        → Tensor 144-dim siap inferensi
"""

import os
import cv2
import numpy as np
import mediapipe as mp

# ─── Konfigurasi ────────────────────────────────────────────────────────────
NUM_LANDMARKS = 33
RAW_FEATURE_DIM = NUM_LANDMARKS * 4  # 132 (x, y, z, visibility)
ENGINEERED_FEATURE_DIM = 12
FEATURE_DIM = RAW_FEATURE_DIM + ENGINEERED_FEATURE_DIM  # 144
MAX_TIMESTEPS = 30
CLASSES = ['Hook', 'Jab', 'Straight', 'Uppercut']

# MediaPipe Tasks API components
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Path ke model pose_landmarker
POSE_MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'config', 'pose_landmarker.task')

# ─── Landmark IDs untuk Engineered Features ─────────────────────────────────
_L_SHOULDER = 11
_R_SHOULDER = 12
_L_ELBOW = 13
_R_ELBOW = 14
_L_WRIST = 15
_R_WRIST = 16
_L_ANKLE = 27
_R_ANKLE = 28


# ─── Fungsi Utilitas ────────────────────────────────────────────────────────
def _get_xyz(frame, landmark_id):
    """Ambil (x, y, z) dari vektor 132-dim untuk landmark tertentu."""
    idx = landmark_id * 4
    return frame[idx], frame[idx + 1], frame[idx + 2]


def _euclidean_3d(p1, p2):
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)


def _angle_at_b(a, b, c):
    """Hitung sudut (radian) di titik b yang dibentuk oleh segmen a-b-c."""
    ba = np.array([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
    bc = np.array([c[0] - b[0], c[1] - b[1], c[2] - b[2]])
    n1 = np.linalg.norm(ba)
    n2 = np.linalg.norm(bc)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_a = np.clip(np.dot(ba, bc) / (n1 * n2), -1.0, 1.0)
    return float(np.arccos(cos_a))


# ─── Normalisasi Spasial ────────────────────────────────────────────────────
def normalize_landmarks(keypoints):
    """
    Normalisasi spasial landmark:
    1. Centering ke Mid-hip (rata-rata Left Hip 23 dan Right Hip 24)
    2. Scaling berdasarkan jarak antar bahu (Left Shoulder 11, Right Shoulder 12)
    Hanya x, y, z yang dinormalisasi. Visibility dipertahankan.
    """
    if sum(keypoints) == 0.0:
        return keypoints

    L_HIP = 23 * 4
    R_HIP = 24 * 4
    L_SHOULDER = 11 * 4
    R_SHOULDER = 12 * 4

    mid_hip_x = (keypoints[L_HIP] + keypoints[R_HIP]) / 2.0
    mid_hip_y = (keypoints[L_HIP + 1] + keypoints[R_HIP + 1]) / 2.0
    mid_hip_z = (keypoints[L_HIP + 2] + keypoints[R_HIP + 2]) / 2.0

    shoulder_dist = np.sqrt(
        (keypoints[L_SHOULDER] - keypoints[R_SHOULDER])**2 +
        (keypoints[L_SHOULDER + 1] - keypoints[R_SHOULDER + 1])**2 +
        (keypoints[L_SHOULDER + 2] - keypoints[R_SHOULDER + 2])**2
    )

    if shoulder_dist == 0:
        shoulder_dist = 1.0

    normalized = []
    for i in range(33):
        idx = i * 4
        nx = (keypoints[idx] - mid_hip_x) / shoulder_dist
        ny = (keypoints[idx + 1] - mid_hip_y) / shoulder_dist
        nz = (keypoints[idx + 2] - mid_hip_z) / shoulder_dist
        normalized.extend([nx, ny, nz, keypoints[idx + 3]])

    return normalized


# ─── Engineered Features (12 fitur kinetik per frame) ───────────────────────
def compute_engineered_features(sequence):
    """
    Menghitung 12 fitur kinetik tambahan dan menambahkannya ke setiap frame.

    Input  : (N, 132) – raw/normalized keypoints
    Output : (N, 144) – original 132 + 12 engineered features

    Fitur baru (per frame, kolom 132 → 143):
        0  elbow_angle_left
        1  elbow_angle_right
        2  hand_extension_diff     (d_right − d_left)
        3  foot_forward_diff
        4  stance_relation
        5  shoulder_rotation       (z_L_shoulder − z_R_shoulder)
        6  wrist_vel_x_ratio_L
        7  wrist_vel_y_ratio_L
        8  wrist_vel_z_ratio_L
        9  wrist_vel_x_ratio_R
       10  wrist_vel_y_ratio_R
       11  wrist_vel_z_ratio_R
    """
    sequence = np.array(sequence, dtype=np.float32)
    N = sequence.shape[0]
    eng = np.zeros((N, ENGINEERED_FEATURE_DIM), dtype=np.float32)
    eps = 1e-8

    for t in range(N):
        frame = sequence[t]

        if np.abs(frame).sum() < eps:
            continue

        l_sh = _get_xyz(frame, _L_SHOULDER)
        r_sh = _get_xyz(frame, _R_SHOULDER)
        l_el = _get_xyz(frame, _L_ELBOW)
        r_el = _get_xyz(frame, _R_ELBOW)
        l_wr = _get_xyz(frame, _L_WRIST)
        r_wr = _get_xyz(frame, _R_WRIST)
        l_an = _get_xyz(frame, _L_ANKLE)
        r_an = _get_xyz(frame, _R_ANKLE)

        # [0] Sudut siku kiri (shoulder→elbow→wrist)
        eng[t, 0] = _angle_at_b(l_sh, l_el, l_wr)
        # [1] Sudut siku kanan
        eng[t, 1] = _angle_at_b(r_sh, r_el, r_wr)

        # [2] Hand extension diff (d_right − d_left)
        d_left = _euclidean_3d(l_wr, l_sh)
        d_right = _euclidean_3d(r_wr, r_sh)
        eng[t, 2] = d_right - d_left

        # [3] Foot forward diff (combined XZ plane)
        dx_foot = r_an[0] - l_an[0]
        dz_foot = r_an[2] - l_an[2]
        foot_mag = np.sqrt(dx_foot**2 + dz_foot**2)
        eng[t, 3] = foot_mag * np.sign(dz_foot) if foot_mag > eps else 0.0

        # [4] Stance relation
        hand_sign = np.sign(eng[t, 2])
        foot_sign = np.sign(eng[t, 3])
        eng[t, 4] = hand_sign * foot_sign

        # [5] Shoulder rotation
        eng[t, 5] = l_sh[2] - r_sh[2]

        # [6-11] Wrist velocity direction ratios
        if t > 0:
            prev = sequence[t - 1]
            if np.abs(prev).sum() > eps:
                prev_l_wr = _get_xyz(prev, _L_WRIST)
                prev_r_wr = _get_xyz(prev, _R_WRIST)

                vx_l = l_wr[0] - prev_l_wr[0]
                vy_l = l_wr[1] - prev_l_wr[1]
                vz_l = l_wr[2] - prev_l_wr[2]
                tot_l = abs(vx_l) + abs(vy_l) + abs(vz_l) + eps

                eng[t, 6] = abs(vx_l) / tot_l
                eng[t, 7] = -vy_l / tot_l
                eng[t, 8] = abs(vz_l) / tot_l

                vx_r = r_wr[0] - prev_r_wr[0]
                vy_r = r_wr[1] - prev_r_wr[1]
                vz_r = r_wr[2] - prev_r_wr[2]
                tot_r = abs(vx_r) + abs(vy_r) + abs(vz_r) + eps

                eng[t, 9] = abs(vx_r) / tot_r
                eng[t, 10] = -vy_r / tot_r
                eng[t, 11] = abs(vz_r) / tot_r

    return np.concatenate([sequence, eng], axis=1).astype(np.float32)


# ─── Padding / Truncation ───────────────────────────────────────────────────
def pad_or_truncate(sequence, max_len=MAX_TIMESTEPS):
    """Standardisasi panjang temporal sequence ke max_len frame."""
    num_frames = sequence.shape[0]
    if num_frames == max_len:
        return sequence
    elif num_frames > max_len:
        return sequence[:max_len, :]
    else:
        pad_len = max_len - num_frames
        padding = np.zeros((pad_len, FEATURE_DIM), dtype=np.float32)
        return np.vstack((sequence, padding))


# ─── Ekstraksi Keypoints dari Video ─────────────────────────────────────────
def extract_keypoints_from_video(video_path):
    """
    Membaca video dan mengekstrak raw keypoints menggunakan MediaPipe PoseLandmarker.

    Returns:
        raw_sequence: np.ndarray shape (N, 132) – raw normalized keypoints
        fps: float – frame rate video
        frame_count: int – total frame yang diproses
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Tidak dapat membuka video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Baca semua frame
    bgr_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        bgr_frames.append(frame)
    cap.release()

    if len(bgr_frames) < 5:
        raise ValueError(f"Video terlalu pendek: hanya {len(bgr_frames)} frame")

    # Ekstraksi keypoints menggunakan PoseLandmarker Tasks API
    model_path = os.path.abspath(POSE_MODEL_PATH)
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    sequence_keypoints = []
    with PoseLandmarker.create_from_options(options) as landmarker:
        timestamp_ms = 0
        for bgr_frame in bgr_frames:
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            timestamp_ms += int(1000 / fps)

            frame_keypoints = []
            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                for landmark in landmarks:
                    vis = landmark.visibility if landmark.visibility is not None else 0.0
                    frame_keypoints.extend([landmark.x, landmark.y, landmark.z, vis])

                # Normalisasi spasial
                frame_keypoints = normalize_landmarks(frame_keypoints)
            else:
                frame_keypoints = [0.0] * RAW_FEATURE_DIM

            sequence_keypoints.append(frame_keypoints)

    raw_sequence = np.array(sequence_keypoints, dtype=np.float32)
    return raw_sequence, fps, len(bgr_frames)


def process_video_full(video_path):
    """
    Pipeline lengkap: Video → Raw Keypoints → Engineered Features → 144-dim sequence.

    Returns:
        features_144: np.ndarray shape (N, 144)
        fps: float
        frame_count: int
    """
    raw_sequence, fps, frame_count = extract_keypoints_from_video(video_path)
    features_144 = compute_engineered_features(raw_sequence)
    return features_144, fps, frame_count
