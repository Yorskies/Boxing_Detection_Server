"""
Boxing Evaluator
=================
Evaluasi kualitas biomekanika pukulan tinju pada frame puncak (peak frame).

Scoring: 60% Model Confidence + 40% Biomechanics Score

Aspek evaluasi per jenis pukulan:
  - Jab / Straight : Ekstensi siku (idealnya lurus ~180°)
  - Hook           : Sudut siku (~90°) dan rotasi bahu
  - Uppercut       : Sudut siku (~90°) dan elevasi tangan

  Tambahan umum:
  - Guard hand position (tangan non-aktif harus dekat wajah)
  - Stance alignment (kuda-kuda)
"""

import numpy as np

from services.boxing_preprocessing import (
    _get_xyz, _euclidean_3d, _angle_at_b,
    _L_SHOULDER, _R_SHOULDER, _L_ELBOW, _R_ELBOW, _L_WRIST, _R_WRIST,
    _L_ANKLE, _R_ANKLE, FEATURE_DIM
)

# Landmark tambahan untuk evaluasi
_NOSE = 0
_L_HIP = 23
_R_HIP = 24


def _determine_active_hand(frame_132):
    """Tentukan tangan mana yang aktif memukul (lebih jauh dari bahu)."""
    l_sh = _get_xyz(frame_132, _L_SHOULDER)
    r_sh = _get_xyz(frame_132, _R_SHOULDER)
    l_wr = _get_xyz(frame_132, _L_WRIST)
    r_wr = _get_xyz(frame_132, _R_WRIST)

    d_left = _euclidean_3d(l_wr, l_sh)
    d_right = _euclidean_3d(r_wr, r_sh)

    if d_left > d_right:
        return "left", d_left, d_right
    else:
        return "right", d_right, d_left


def evaluate_boxing_peak(feature_144, label):
    """
    Evaluasi kualitas pukulan pada satu peak frame.

    Args:
        feature_144: list atau np.ndarray (144,) – fitur lengkap pada peak frame
        label: str – jenis pukulan (Hook/Jab/Straight/Uppercut)

    Returns:
        dict: {
            biomechanics_score: float (0.0–1.0),
            feedback: list of str,
            details: dict
        }
    """
    feature = np.array(feature_144, dtype=np.float32)
    frame = feature[:132]  # Raw keypoints
    feedback = []
    scores = []  # List of individual check scores (0.0–1.0)

    active_hand, active_dist, passive_dist = _determine_active_hand(frame)

    # ─── Ambil posisi joint ────────────────────────────────────────────
    l_sh = _get_xyz(frame, _L_SHOULDER)
    r_sh = _get_xyz(frame, _R_SHOULDER)
    l_el = _get_xyz(frame, _L_ELBOW)
    r_el = _get_xyz(frame, _R_ELBOW)
    l_wr = _get_xyz(frame, _L_WRIST)
    r_wr = _get_xyz(frame, _R_WRIST)
    nose = _get_xyz(frame, _NOSE)

    if active_hand == "left":
        active_sh, active_el, active_wr = l_sh, l_el, l_wr
        passive_sh, passive_el, passive_wr = r_sh, r_el, r_wr
        hand_label = "Kiri"
    else:
        active_sh, active_el, active_wr = r_sh, r_el, r_wr
        passive_sh, passive_el, passive_wr = l_sh, l_el, l_wr
        hand_label = "Kanan"

    active_elbow_angle = _angle_at_b(active_sh, active_el, active_wr)
    active_elbow_deg = np.degrees(active_elbow_angle)

    details = {
        "active_hand": hand_label,
        "active_elbow_angle_deg": round(float(active_elbow_deg), 1),
    }

    # ─── Evaluasi per Jenis Pukulan ────────────────────────────────────

    if label in ("Jab", "Straight"):
        # Cek 1: Ekstensi siku (ideal: 160°–180°)
        ideal_min, ideal_max = 155.0, 180.0
        if active_elbow_deg >= ideal_min:
            scores.append(1.0)
            feedback.append(
                f"✅ Ekstensi siku {hand_label} baik: {active_elbow_deg:.1f}° "
                f"(ideal {ideal_min:.0f}°–{ideal_max:.0f}°)"
            )
        elif active_elbow_deg >= 130.0:
            ratio = (active_elbow_deg - 90.0) / (ideal_min - 90.0)
            scores.append(min(ratio, 1.0))
            feedback.append(
                f"⚠️ Siku {hand_label} kurang lurus: {active_elbow_deg:.1f}° "
                f"(ideal {ideal_min:.0f}°–{ideal_max:.0f}°). "
                f"Luruskan lengan lebih jauh saat memukul."
            )
        else:
            scores.append(0.3)
            feedback.append(
                f"❌ Siku {hand_label} terlalu bengkok: {active_elbow_deg:.1f}° "
                f"(ideal {ideal_min:.0f}°–{ideal_max:.0f}°). "
                f"Lengan harus lurus penuh saat {label}."
            )

        details["ideal_elbow_range"] = f"{ideal_min:.0f}°–{ideal_max:.0f}°"

    elif label == "Hook":
        # Cek 1: Sudut siku (ideal: 80°–110° untuk Hook)
        ideal_min, ideal_max = 75.0, 115.0
        if ideal_min <= active_elbow_deg <= ideal_max:
            scores.append(1.0)
            feedback.append(
                f"✅ Sudut siku Hook {hand_label} ideal: {active_elbow_deg:.1f}° "
                f"(ideal {ideal_min:.0f}°–{ideal_max:.0f}°)"
            )
        elif 60.0 <= active_elbow_deg <= 130.0:
            if active_elbow_deg < ideal_min:
                diff = ideal_min - active_elbow_deg
            else:
                diff = active_elbow_deg - ideal_max
            scores.append(max(0.4, 1.0 - diff / 30.0))
            feedback.append(
                f"⚠️ Sudut siku Hook {hand_label}: {active_elbow_deg:.1f}° "
                f"(ideal {ideal_min:.0f}°–{ideal_max:.0f}°). "
                f"Perhatikan sudut siku saat melakukan Hook."
            )
        else:
            scores.append(0.2)
            feedback.append(
                f"❌ Sudut siku Hook {hand_label} tidak tepat: {active_elbow_deg:.1f}° "
                f"(ideal {ideal_min:.0f}°–{ideal_max:.0f}°). "
                f"Hook membutuhkan siku tertekuk ~90°."
            )

        # Cek 2: Rotasi bahu
        shoulder_rot = abs(l_sh[2] - r_sh[2])
        details["shoulder_rotation"] = round(float(shoulder_rot), 4)
        if shoulder_rot > 0.15:
            scores.append(1.0)
            feedback.append(
                f"✅ Rotasi bahu baik ({shoulder_rot:.3f}). Tubuh berputar dengan benar."
            )
        elif shoulder_rot > 0.08:
            scores.append(0.6)
            feedback.append(
                f"⚠️ Rotasi bahu kurang ({shoulder_rot:.3f}). "
                f"Putar pinggul dan bahu lebih kuat untuk meningkatkan tenaga Hook."
            )
        else:
            scores.append(0.3)
            feedback.append(
                f"❌ Rotasi bahu sangat kurang ({shoulder_rot:.3f}). "
                f"Hook memerlukan rotasi tubuh yang signifikan."
            )

        details["ideal_elbow_range"] = f"{ideal_min:.0f}°–{ideal_max:.0f}°"

    elif label == "Uppercut":
        # Cek 1: Sudut siku (ideal: 75°–110° untuk Uppercut)
        ideal_min, ideal_max = 70.0, 115.0
        if ideal_min <= active_elbow_deg <= ideal_max:
            scores.append(1.0)
            feedback.append(
                f"✅ Sudut siku Uppercut {hand_label} ideal: {active_elbow_deg:.1f}° "
                f"(ideal {ideal_min:.0f}°–{ideal_max:.0f}°)"
            )
        elif 50.0 <= active_elbow_deg <= 135.0:
            if active_elbow_deg < ideal_min:
                diff = ideal_min - active_elbow_deg
            else:
                diff = active_elbow_deg - ideal_max
            scores.append(max(0.4, 1.0 - diff / 30.0))
            feedback.append(
                f"⚠️ Sudut siku Uppercut {hand_label}: {active_elbow_deg:.1f}° "
                f"(ideal {ideal_min:.0f}°–{ideal_max:.0f}°). "
                f"Pastikan siku cukup tertekuk saat Uppercut."
            )
        else:
            scores.append(0.2)
            feedback.append(
                f"❌ Sudut siku Uppercut {hand_label} tidak tepat: {active_elbow_deg:.1f}° "
                f"(ideal {ideal_min:.0f}°–{ideal_max:.0f}°). "
                f"Uppercut membutuhkan siku tertekuk dari bawah ke atas."
            )

        # Cek 2: Elevasi tangan (wrist harus lebih tinggi dari siku)
        # Dalam koordinat normalized, Y kecil = lebih tinggi
        if active_wr[1] < active_el[1]:
            scores.append(1.0)
            feedback.append(
                f"✅ Tangan {hand_label} naik di atas siku. Arah Uppercut benar ke atas."
            )
        else:
            scores.append(0.4)
            feedback.append(
                f"⚠️ Tangan {hand_label} tidak cukup naik. "
                f"Uppercut harus mengarah dari bawah ke atas (ke dagu lawan)."
            )

        details["ideal_elbow_range"] = f"{ideal_min:.0f}°–{ideal_max:.0f}°"

    # ─── Evaluasi Umum (semua pukulan) ────────────────────────────────

    # Cek Guard Hand (tangan pasif harus dekat wajah/dagu)
    guard_dist = _euclidean_3d(passive_wr, nose)
    details["guard_hand_distance"] = round(float(guard_dist), 4)

    if guard_dist < 0.8:
        scores.append(1.0)
        feedback.append(
            f"✅ Guard hand {('Kanan' if hand_label == 'Kiri' else 'Kiri')} "
            f"tetap menjaga wajah. Pertahanan baik."
        )
    elif guard_dist < 1.2:
        scores.append(0.5)
        feedback.append(
            f"⚠️ Guard hand {('Kanan' if hand_label == 'Kiri' else 'Kiri')} "
            f"agak jauh dari wajah (jarak: {guard_dist:.2f}). "
            f"Jaga tangan yang tidak memukul tetap di dekat dagu untuk perlindungan."
        )
    else:
        scores.append(0.2)
        feedback.append(
            f"❌ Guard hand {('Kanan' if hand_label == 'Kiri' else 'Kiri')} "
            f"terlalu jauh dari wajah (jarak: {guard_dist:.2f}). "
            f"PENTING: Selalu lindungi dagu dengan tangan yang tidak memukul!"
        )

    # ─── Hitung Skor Biomekanik ────────────────────────────────────────
    if scores:
        biomechanics_score = float(np.mean(scores))
    else:
        biomechanics_score = 0.5  # fallback

    return {
        "biomechanics_score": round(biomechanics_score, 4),
        "feedback": feedback,
        "details": details
    }


def calculate_total_score(model_confidence, biomechanics_score):
    """
    Hitung skor total gabungan.
    Pembobotan: 60% kepercayaan model + 40% skor biomekanik.

    Args:
        model_confidence: float (0.0–1.0)
        biomechanics_score: float (0.0–1.0)

    Returns:
        float: skor total (0–100)
    """
    return round((model_confidence * 60) + (biomechanics_score * 40), 2)
