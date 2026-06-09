from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
import os
import cv2
import uuid
import numpy as np
import time

from services.boxing_inference_service import predict_boxing
from evaluator.boxing_evaluator import evaluate_boxing_peak, calculate_total_score
from utils.boxing_video_save import save_boxing_annotated_video

routes_bp = Blueprint('routes_bp', __name__)
UPLOAD_DIR = os.path.join("static", "uploads")
FRAME_DIR = os.path.join("static", "frames")
RAW_FRAME_DIR = os.path.join("static", "frames_raw")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FRAME_DIR, exist_ok=True)
os.makedirs(RAW_FRAME_DIR, exist_ok=True)

@routes_bp.route('/')
def index():
    return jsonify({'status': 'success', 'message': 'Boxing AI server is running!'})

# ═══════════════════════════════════════════════════════════════════════════
# BOXING ENDPOINT
# ═══════════════════════════════════════════════════════════════════════════


@routes_bp.route('/evaluate-boxing', methods=['POST'])
def evaluate_boxing():
    """
    Endpoint evaluasi pukulan tinju.

    Alur:
      1. User mengirim video + target gerakan (Hook/Jab/Straight/Uppercut)
      2. Gate 1: Model memvalidasi apakah gerakan target ditemukan
      3. Kinematic Peak Selection: Menemukan frame puncak tiap gerakan
      4. Evaluasi biomekanik pada peak frame
      5. Render video anotasi
      6. Return JSON dengan skor, feedback, dan URL video

    Form Data:
      - video: file video (mp4/avi/mov)
      - target: str – jenis pukulan yang ingin dievaluasi
    """
    BASE_URL = request.host_url.rstrip('/')

    video = request.files.get('video')
    target_label = request.form.get('target', '').strip()

    if not video or not target_label:
        return jsonify({
            'status': 'error',
            'message': 'Video dan target gerakan harus dikirim.'
        }), 400

    # Simpan video
    filename = secure_filename(video.filename)
    save_path = os.path.join(UPLOAD_DIR, filename)
    video.save(save_path)
    time.sleep(0.3)

    if not os.path.exists(save_path):
        return jsonify({
            'status': 'error',
            'message': 'Video tidak berhasil disimpan di server'
        }), 500

    # Validasi video
    cap_test = cv2.VideoCapture(save_path)
    if not cap_test.isOpened():
        return jsonify({
            'status': 'error',
            'message': 'Gagal membuka video dengan OpenCV'
        }), 500

    total_frames = int(cap_test.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_test.release()
    if total_frames < 10:
        return jsonify({
            'status': 'error',
            'message': f'Jumlah frame terlalu sedikit: {total_frames}'
        }), 400

    # ── Gate 1 + Inferensi + Kinematic Peak Selection ──
    result = predict_boxing(save_path, target_label)

    if result["status"] != "success":
        return jsonify(result)

    # ── Evaluasi Biomekanik pada setiap Peak Frame ──
    evaluations = []
    for peak in result["peaks"]:
        # Evaluasi kualitas pukulan
        eval_result = evaluate_boxing_peak(peak["feature"], peak["label"])

        # Hitung skor total (60% confidence + 40% biomechanics)
        total_score = calculate_total_score(
            peak["confidence"],
            eval_result["biomechanics_score"]
        )

        # Simpan snapshot peak frame
        cap = cv2.VideoCapture(save_path)
        raw_image_url = None
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_FRAMES, peak["index"])
            ret, raw_frame = cap.read()
            if ret:
                raw_filename = f"{uuid.uuid4().hex}_boxing_peak.jpg"
                raw_path = os.path.join(RAW_FRAME_DIR, raw_filename)
                cv2.imwrite(raw_path, raw_frame)
                raw_image_url = f"{BASE_URL}/static/frames_raw/{raw_filename}"
            cap.release()

        evaluations.append({
            "index": peak["index"],
            "label": peak["label"],
            "confidence": peak["confidence"],
            "score": total_score,
            "biomechanics_score": eval_result["biomechanics_score"],
            "feedback": eval_result["feedback"],
            "details": eval_result["details"],
            "raw_image_url": raw_image_url,
        })

    # ── Render video anotasi ──
    peak_for_render = []
    for ev in evaluations:
        peak_for_render.append({
            "index": ev["index"],
            "label": ev["label"],
            "confidence": ev["confidence"],
            "score": ev["score"],
            "feedback": ev["feedback"]
        })

    final_video_path = save_boxing_annotated_video(save_path, peak_for_render)
    final_video_url = None
    if final_video_path:
        final_video_url = f"{BASE_URL}/{final_video_path.replace(os.sep, '/')}"

    return jsonify({
        "status": "success",
        "target": result["target"],
        "count": len(evaluations),
        "total_frames": result["total_frames"],
        "fps": result["fps"],
        "evaluations": evaluations,
        "videoUrl": final_video_url
    })
