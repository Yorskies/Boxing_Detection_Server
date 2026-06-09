"""
Boxing Inference Service
=========================
Layanan inferensi untuk model klasifikasi pukulan tinju (AttentionBiLSTM).

Alur:
  1. Load model PyTorch (Skenario 1)
  2. Sliding Window Classification (window=30, stride=5)
  3. Segmentasi gerakan berdasarkan label prediksi
  4. Gating: validasi apakah gerakan target ditemukan
  5. Kinematic Peak Selection per jenis pukulan
  6. Return peak frames + metadata
"""

import os
import numpy as np
import torch
import torch.nn.functional as F

from models.boxing_model import AttentionBiLSTM
from services.boxing_preprocessing import (
    process_video_full, pad_or_truncate,
    _get_xyz, _euclidean_3d, _angle_at_b,
    _L_SHOULDER, _R_SHOULDER, _L_ELBOW, _R_ELBOW, _L_WRIST, _R_WRIST,
    CLASSES, MAX_TIMESTEPS, FEATURE_DIM
)

# ─── Load Model ─────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'boxing_best_model.pth')

# Skenario 1: hidden_size=64, num_layers=1, dropout=0.3
_model = AttentionBiLSTM(
    input_size=144,
    hidden_size=64,
    num_layers=1,
    num_classes=4,
    dropout_rate=0.3
)
_state = torch.load(os.path.abspath(MODEL_PATH), map_location=DEVICE, weights_only=True)
_model.load_state_dict(_state)
_model.to(DEVICE).eval()

print(f"✅ Boxing model loaded on {DEVICE}")


# ─── Inferensi Single Window ────────────────────────────────────────────────
def _infer_single(sequence_30):
    """Inferensi satu window 30-frame, return (label, confidence, probs_array)."""
    tensor = torch.tensor(sequence_30, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = _model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    idx = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx]), probs


# ─── Sliding Window Classification ──────────────────────────────────────────
def _sliding_window_classify(features_144, stride=5):
    """
    Jalankan sliding window classification pada seluruh sequence.

    Args:
        features_144: np.ndarray (N, 144)
        stride: langkah geser window

    Returns:
        list of dict: [{start, end, label, confidence, probs}, ...]
    """
    N = features_144.shape[0]
    window_size = MAX_TIMESTEPS  # 30

    if N < window_size:
        padded = pad_or_truncate(features_144)
        label, conf, probs = _infer_single(padded)
        return [{
            "start": 0,
            "end": N - 1,
            "label": label,
            "confidence": conf,
            "probs": probs
        }]

    results = []
    for i in range(0, N - window_size + 1, stride):
        window = features_144[i:i + window_size]
        label, conf, probs = _infer_single(window)
        results.append({
            "start": i,
            "end": i + window_size - 1,
            "label": label,
            "confidence": conf,
            "probs": probs
        })

    return results


# ─── Temporal NMS (Non-Maximum Suppression) ─────────────────────────────────
def _temporal_nms(window_results, confidence_threshold=0.6, min_gap=15):
    """
    Menggabungkan window predictions menjadi segmen gerakan yang stabil.

    Returns:
        list of dict: [{start, end, label, confidence, windows}, ...]
    """
    if not window_results:
        return []

    # Filter window dengan confidence rendah
    confident = [w for w in window_results if w["confidence"] >= confidence_threshold]
    if not confident:
        return []

    # Gabungkan window berurutan dengan label yang sama
    segments = []
    current_seg = {
        "start": confident[0]["start"],
        "end": confident[0]["end"],
        "label": confident[0]["label"],
        "confidences": [confident[0]["confidence"]],
        "windows": [confident[0]]
    }

    for w in confident[1:]:
        if w["label"] == current_seg["label"] and w["start"] - current_seg["end"] <= min_gap:
            # Gabungkan ke segmen sekarang
            current_seg["end"] = w["end"]
            current_seg["confidences"].append(w["confidence"])
            current_seg["windows"].append(w)
        else:
            # Simpan segmen lama, mulai segmen baru
            current_seg["confidence"] = float(np.mean(current_seg["confidences"]))
            segments.append(current_seg)
            current_seg = {
                "start": w["start"],
                "end": w["end"],
                "label": w["label"],
                "confidences": [w["confidence"]],
                "windows": [w]
            }

    # Simpan segmen terakhir
    current_seg["confidence"] = float(np.mean(current_seg["confidences"]))
    segments.append(current_seg)

    # Buang segmen yang terlalu pendek (kurang dari 2 window)
    segments = [s for s in segments if len(s["windows"]) >= 2]

    return segments


# ─── Kinematic Peak Selection ───────────────────────────────────────────────
def _find_kinematic_peak(segment, features_144):
    """
    Menentukan frame puncak gerakan berdasarkan karakteristik kinetik pukulan.

    Strategi per jenis pukulan:
        - Jab / Straight : Frame dengan ekstensi lengan terjauh (wrist-to-shoulder max)
        - Hook           : Frame dengan sudut siku terdekat ke 90° + rotasi bahu tinggi
        - Uppercut       : Frame dengan posisi Y (vertikal) pergelangan tangan tertinggi

    Args:
        segment: dict berisi start, end, label
        features_144: np.ndarray (N, 144) – seluruh fitur video

    Returns:
        dict: {index, label, confidence, feature_144}
    """
    label = segment["label"]
    start = segment["start"]
    end = min(segment["end"], features_144.shape[0] - 1)

    best_idx = start
    best_score = -np.inf

    for t in range(start, end + 1):
        frame = features_144[t, :132]  # Raw 132-dim keypoints

        if np.abs(frame).sum() < 1e-8:
            continue

        l_sh = _get_xyz(frame, _L_SHOULDER)
        r_sh = _get_xyz(frame, _R_SHOULDER)
        l_el = _get_xyz(frame, _L_ELBOW)
        r_el = _get_xyz(frame, _R_ELBOW)
        l_wr = _get_xyz(frame, _L_WRIST)
        r_wr = _get_xyz(frame, _R_WRIST)

        if label in ("Jab", "Straight"):
            # ── Ekstensi Lengan Maksimum ──
            # Cari tangan yang lebih jauh dari bahu → tangan pemukul
            d_left = _euclidean_3d(l_wr, l_sh)
            d_right = _euclidean_3d(r_wr, r_sh)
            score = max(d_left, d_right)

        elif label == "Hook":
            # ── Sudut Siku ~90° + Rotasi Bahu Maksimum ──
            # Hook ideal: siku ~90° (π/2 ≈ 1.57 rad) dan bahu berputar
            angle_l = _angle_at_b(l_sh, l_el, l_wr)
            angle_r = _angle_at_b(r_sh, r_el, r_wr)

            # Pilih tangan dengan ekstensi lebih jauh (tangan pemukul)
            d_left = _euclidean_3d(l_wr, l_sh)
            d_right = _euclidean_3d(r_wr, r_sh)

            if d_left > d_right:
                elbow_angle = angle_l
            else:
                elbow_angle = angle_r

            # Skor: seberapa dekat ke 90° (semakin dekat semakin baik)
            # Ditambah rotasi bahu sebagai bonus
            angle_diff = abs(elbow_angle - (np.pi / 2))
            shoulder_rotation = abs(l_sh[2] - r_sh[2])
            # Skor negatif dari angle_diff (semakin kecil diff = semakin bagus)
            score = -angle_diff + shoulder_rotation * 2.0

        elif label == "Uppercut":
            # ── Posisi Y (Vertikal) Pergelangan Tangan Tertinggi ──
            # Dalam koordinat normalized, Y kecil = atas
            # Jadi cari Y terkecil (posisi tertinggi) dari wrist
            d_left = _euclidean_3d(l_wr, l_sh)
            d_right = _euclidean_3d(r_wr, r_sh)

            if d_left > d_right:
                # Tangan kiri aktif → cari Y terkecil
                score = -l_wr[1]  # Negatif karena Y kecil = atas
            else:
                score = -r_wr[1]

        else:
            # Fallback: ekstensi tangan terbesar
            d_left = _euclidean_3d(l_wr, l_sh)
            d_right = _euclidean_3d(r_wr, r_sh)
            score = max(d_left, d_right)

        if score > best_score:
            best_score = score
            best_idx = t

    # Hitung confidence rata-rata dari window-window di segmen ini
    avg_conf = segment["confidence"]

    return {
        "index": int(best_idx),
        "label": label,
        "confidence": round(avg_conf, 4),
        "feature": features_144[best_idx].tolist()
    }


# ─── Public API ─────────────────────────────────────────────────────────────
def predict_boxing(video_path, target_label):
    """
    Pipeline inferensi lengkap untuk tinju.

    Alur:
      1. Preprocessing video → 144-dim features
      2. Sliding window classification
      3. Temporal NMS → segmen gerakan stabil
      4. Gate 1: Validasi apakah gerakan target ditemukan
      5. Kinematic Peak Selection pada segmen target
      6. Return peak frames + metadata

    Args:
        video_path: str – path ke file video
        target_label: str – gerakan target dari user (Hook/Jab/Straight/Uppercut)

    Returns:
        dict: {status, target, count, peaks: [{index, label, confidence, feature}]}
    """
    # Validasi target label
    target_label_normalized = target_label.strip().capitalize()
    if target_label_normalized not in CLASSES:
        return {
            "status": "error",
            "message": f"Gerakan '{target_label}' tidak dikenali. "
                       f"Pilihan yang tersedia: {', '.join(CLASSES)}"
        }

    # 1. Preprocessing
    try:
        features_144, fps, frame_count = process_video_full(video_path)
    except ValueError as e:
        return {"status": "error", "message": str(e)}

    if features_144.shape[0] < 10:
        return {
            "status": "error",
            "message": f"Video terlalu pendek setelah preprocessing: {features_144.shape[0]} frame"
        }

    # 2. Sliding Window Classification
    window_results = _sliding_window_classify(features_144, stride=5)

    # 3. Temporal NMS
    segments = _temporal_nms(window_results, confidence_threshold=0.6, min_gap=15)

    if not segments:
        return {
            "status": "error",
            "message": "Tidak ada gerakan yang terdeteksi dengan confidence tinggi dalam video. "
                       "Pastikan video menampilkan gerakan tinju dengan jelas."
        }

    # 4. Gate 1: Filter segmen yang cocok dengan target
    matching_segments = [s for s in segments if s["label"].lower() == target_label_normalized.lower()]

    if not matching_segments:
        detected_labels = list(set(s["label"] for s in segments))
        return {
            "status": "error",
            "message": f"Gerakan '{target_label_normalized}' tidak ditemukan dalam video. "
                       f"Gerakan yang terdeteksi: {', '.join(detected_labels)}. "
                       f"Harap ulangi latihan dengan gerakan yang benar."
        }

    # 5. Kinematic Peak Selection
    peaks = []
    for seg in matching_segments:
        peak = _find_kinematic_peak(seg, features_144)
        peaks.append(peak)

    return {
        "status": "success",
        "target": target_label_normalized,
        "count": len(peaks),
        "total_frames": int(frame_count),
        "fps": float(fps),
        "peaks": peaks
    }
