import requests
import time
import os
import json

SERVER_URL = "http://127.0.0.1:5000"  # Ganti ke IP publik jika deploy

def test_evaluate_multi(video_path, target_gerakan):
    url = f"{SERVER_URL}/evaluate-multi"
    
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

        print(f"=== /evaluate-multi (target: {target_gerakan}) ===")
        start = time.time()
        response = requests.post(url, files=files, data=data)
        duration = time.time() - start

    try:
        result = response.json()
        print(json.dumps(result, indent=2))

        # Simpan hasil evaluasi ke file
        with open("hasil_evaluasi.json", "w") as outfile:
            json.dump(result, outfile, indent=2)

    except Exception as e:
        print("❌ Gagal decode JSON:", e)
        print("Raw response:")
        print(response.text)

    print(f"⏱️  Durasi: {duration:.2f} detik\n")


if __name__ == "__main__":
    test_video = "tes2.mp4"  # Pastikan path sesuai
    test_evaluate_multi(test_video, target_gerakan="uraken_tsuki")
