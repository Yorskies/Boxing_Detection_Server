# 🥊 Boxing AI Inference Server

Backend server berbasis Flask yang digunakan untuk melakukan analisis biomekanik dan klasifikasi pukulan tinju menggunakan **MediaPipe** dan **PyTorch**. Server ini menerima input video latihan tinju, melakukan analisis kinematic, menghitung skor biomekanik, serta mengembalikan hasil analisis beserta video beranotasi.

---

## 🛠️ Tech Stack & Dependencies

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.x-lightgrey?logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Inference-orange?logo=pytorch&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Computer%20Vision-blue?logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Video%20Processing-green?logo=opencv&logoColor=white)

---

## 📂 Struktur Proyek

```text
Server/
├── api/
│   └── routes.py                 # Endpoint routing Flask
├── config/                       # Konfigurasi aplikasi
├── evaluator/
│   └── boxing_evaluator.py       # Logika kalkulasi skor & feedback biomekanik
├── models/                       # Model PyTorch / MediaPipe weights
├── services/
│   └── boxing_inference_service.py # Deteksi pose dan klasifikasi gerakan
├── static/
│   ├── frames/                   # Penyimpanan frame beranotasi
│   ├── frames_raw/               # Penyimpanan frame raw
│   └── uploads/                  # Tempat penyimpanan video yang diunggah
├── utils/
│   └── boxing_video_save.py      # Utilitas render video anotasi
├── app.py                        # Entrypoint utama aplikasi
└── requirements.txt              # Daftar dependensi Python
```

---

## ⚙️ Instalasi & Setup

Ikuti langkah-langkah di bawah ini untuk menjalankan server secara lokal:

### 1. Buat & Aktifkan Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Cara Menjalankan Server

Jalankan perintah berikut pada direktori utama:

```bash
python app.py
```

Server akan aktif secara default pada alamat: **`http://localhost:5000`** atau **`http://0.0.0.0:5000`**

---

## 🔌 API Endpoints

### 1. Cek Status Server
*   **Endpoint:** `GET /`
*   **Response:**
    ```json
    {
      "status": "success",
      "message": "Boxing AI server is running!"
    }
    ```

### 2. Evaluasi Gerakan Tinju
*   **Endpoint:** `POST /evaluate-boxing`
*   **Content-Type:** `multipart/form-data`
*   **Request Body:**
    *   `video` (File): File video latihan tinju (`.mp4`, `.avi`, `.mov`).
    *   `target` (Text): Jenis pukulan target (contoh: `Jab`, `Hook`, `Straight`, `Uppercut`).
*   **Response (200 OK):**
    ```json
    {
      "status": "success",
      "target": "Hook",
      "count": 1,
      "total_frames": 120,
      "fps": 30,
      "evaluations": [
        {
          "index": 45,
          "label": "Hook",
          "confidence": 0.92,
          "score": 88.5,
          "biomechanics_score": 85.0,
          "feedback": "Gerakan hook Anda cukup stabil, pertahankan sudut siku mendekati 90 derajat.",
          "details": {
            "elbow_angle": 92.4,
            "shoulder_hip_alignment": true
          },
          "raw_image_url": "http://localhost:5000/static/frames_raw/xxxx_boxing_peak.jpg"
        }
      ],
      "videoUrl": "http://localhost:5000/static/uploads/annotated_xxxx.mp4"
    }
    ```
