"""
Test Client untuk Boxing Inference Endpoint
=============================================
Script sederhana untuk menguji endpoint /evaluate-boxing
"""

import requests
import time
import os
import json

SERVER_URL = "http://127.0.0.1:5000"


def test_evaluate_boxing(video_path, target_gerakan):
    """
    Mengirim video tinju ke endpoint /evaluate-boxing dan menampilkan hasilnya.

    Args:
        video_path: str – path ke file video
        target_gerakan: str – jenis pukulan target (Hook/Jab/Straight/Uppercut)
    """
    url = f"{SERVER_URL}/evaluate-boxing"

    if not os.path.exists(video_path):
        print(f"❌ File tidak ditemukan: {video_path}")
        return

    with open(video_path, 'rb') as f:
        files = {
            'video': (os.path.basename(video_path), f, 'video/mp4')
        }
        data = {
            'target': target_gerakan
        }

        print(f"\n{'='*60}")
        print(f"🥊 Boxing Evaluation Test")
        print(f"{'='*60}")
        print(f"  Video  : {os.path.basename(video_path)}")
        print(f"  Target : {target_gerakan}")
        print(f"  Server : {url}")
        print(f"{'='*60}")

        start = time.time()
        response = requests.post(url, files=files, data=data)
        duration = time.time() - start

    try:
        result = response.json()
        print(f"\n📊 Response (HTTP {response.status_code}):")
        print(json.dumps(result, indent=2, ensure_ascii=False))

        # Simpan hasil ke file
        output_file = "hasil_evaluasi_boxing.json"
        with open(output_file, "w", encoding="utf-8") as outfile:
            json.dump(result, outfile, indent=2, ensure_ascii=False)
        print(f"\n💾 Hasil disimpan ke: {output_file}")

        # Tampilkan ringkasan
        if result.get("status") == "success":
            print(f"\n{'─'*40}")
            print(f"📋 RINGKASAN")
            print(f"{'─'*40}")
            print(f"  Target    : {result.get('target')}")
            print(f"  Ditemukan : {result.get('count')} gerakan")
            for i, ev in enumerate(result.get("evaluations", [])):
                print(f"\n  ── Pukulan #{i+1} ──")
                print(f"  Label       : {ev.get('label')}")
                print(f"  Confidence  : {ev.get('confidence', 0)*100:.1f}%")
                print(f"  Biomech     : {ev.get('biomechanics_score', 0)*100:.1f}%")
                print(f"  Total Score : {ev.get('score', 0):.1f}/100")
                print(f"  Peak Frame  : #{ev.get('index')}")
                for fb in ev.get("feedback", []):
                    print(f"    {fb}")
            if result.get("videoUrl"):
                print(f"\n  🎬 Video URL: {result['videoUrl']}")

    except Exception as e:
        print(f"❌ Gagal decode JSON: {e}")
        print("Raw response:")
        print(response.text)

    print(f"\n⏱️  Durasi: {duration:.2f} detik")


if __name__ == "__main__":
    # Ganti path video dan target sesuai kebutuhan
    test_video = "contoh_video.mp4"  # Pastikan ada video tinju di folder Server
    test_evaluate_boxing(test_video, target_gerakan="Jab")
