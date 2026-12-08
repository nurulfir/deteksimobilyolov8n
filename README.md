# Deteksi Objek Kendaraan pada Citra — Fokus Hatchback
### TIF701 Kecerdasan Buatan — Topik 10: Object Detection with CNN-based Detector

| | |
|---|---|
| Anggota 1 | **[Muhammad Arif Mulyanto — 312310359]** (pendahuluan & kajian teori) |
| Anggota 2 | **[Bayu Aji Yuwono — 312310492]** (dataset, preprocessing, EDA) |
| Anggota 3 | **[Muhammad Nurul Firdaus — 312310495]** (model, training, evaluasi) |
| Deadline | 21 Desember 2026 |

## 1. Ringkasan
Proyek ini mendeteksi kendaraan pada citra dengan **YOLOv8n** (CNN-based one-stage detector) dan melaporkan metrik deteksi **Precision, Recall, mAP@0.5, dan mAP@0.5:0.95** — secara overall dan per kelas, dengan fokus pada kelas **Hatchback** (indeks 4). Model utama (pretrained COCO) dibandingkan dengan **baseline**: arsitektur & hyperparameter sama tetapi dilatih dari nol (tanpa transfer learning).

## 2. Dataset
**Vehicle Body Style Dataset** — [Roboflow Universe](https://universe.roboflow.com/hannah-allen-s-workspace/vehicle-body-style-dataset-hype0/dataset/1)
- **Sumber data**: CompCars (Yang et al., *Large-Scale Car Dataset for Fine-Grained Categorization and Verification*, CVPR 2015)
- **Lisensi**: CC BY 4.0
- **Format**: YOLOv8 (`images/` + `labels/`, format `class cx cy w h` ternormalisasi)
- **Resolusi**: 640×640 (auto-orient + stretch, tanpa augmentasi bawaan dataset)
- **Kelas (12)**: Convertible, Crossover, Fastback, Hardtop Convertible, **Hatchback (idx 4)**, MPV, Minibus, Pickup Truck, SUV, Sedan, Sports, Wagon

| Split | Gambar | Box | Hatchback |
|---|---|---|---|
| train | 7014 | 7014 | 590 |
| valid | 1999 | 1999 | 166 |
| test | 987 | 987 | 81 |
| **Total** | **10000** | **10000** | **837** |

**Integritas data (anti-leakage):**
- Split bawaan Roboflow sudah dipisah berdasarkan **citra sumber**, sehingga tidak ada gambar yang bocor antar split.
- **Test set hanya dipakai untuk evaluasi akhir** — tidak pernah dipakai untuk memilih hyperparameter atau checkpoint (checkpoint dipilih dari metrik **validasi**).
- Rasio ~70/20/10 ditentukan oleh penyedia dataset; tidak ada perubahan split oleh kami.

**Lampiran data:**
- `vehicle_body_style.zip` (±556 MB) — dataset lengkap untuk diunggah ke Google Drive
- `hatchback_demo.zip` (±101 MB) — 554 foto galeri hatchback untuk uji inferensi kualitatif (tanpa anotasi)
- `Hatchback/` — folder asli foto hatchback (sama isinya dengan zip di atas)

## 3. Struktur Repositori
```
hacthback/
├── README.md                          ← file ini
├── index.html · evaluation.html       ← dashboard statis (GitHub Pages)
│   training.html · dataset.html · demo.html
├── assets/
│   ├── css/style.css                  ← gaya situs
│   ├── js/charts.js                   ← tabel & grafik (Chart.js)
│   ├── js/inference.js                ← inferensi ONNX di browser
│   └── img/                           ← kurva, confusion matrix, contoh prediksi
├── data/                              ← metrics/per_class/epochs/classes.json
├── model/                             ← yolov8n.onnx (demo) + best.pt + best_scratch.pt
├── notebook/
│   └── yolov8_hatchback_detection.ipynb   ← pipeline utama (Colab)
├── vehicle_body_style/                ← dataset YOLOv8 (data.yaml, train/valid/test) [di-gitignore]
├── scripts/                           ← utilitas (EDA, smoke test, generator, verifikasi)
├── outputs/                           ← hasil run lokal [di-gitignore]
├── laporan/                           ← laporan 10–15 hal + daftar rujukan
└── presentasi/                        ← outline slide
```

## 4. Cara Menjalankan (Google Colab, GPU gratis)
1. Unggah `vehicle_body_style.zip` dan `hatchback_demo.zip` ke Google Drive (mis. folder `tif701/`).
2. Buka `notebook/yolov8_hatchback_detection.ipynb` di Colab → **Change runtime → GPU (T4)**.
3. Ubah `ZIP_PATH` di sel *Akses Dataset* sesuai lokasi zip di Drive.
4. Jalankan sel secara berurutan:
   - Setup & akses dataset
   - EDA (distribusi kelas + visualisasi bbox)
   - Training model utama (`yolov8n.pt`, 50 epoch)
   - Training baseline (`yolov8n.yaml` / dari nol) — bisa dimatikan via `RUN_BASELINE=False`
   - Evaluasi pada **test split** (precision, recall, mAP, per kelas)
   - Inferensi kualitatif + ekspor `artifacts.zip`

**Hyperparameter utama:** optimizer SGD (lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=5e-4, warmup 3 epoch), imgsz 640, batch 16, epochs 50, seed 0, device GPU Colab.

**Lokal (opsional, CPU/sakit):**
```bash
pip install ultralytics
python scripts/smoke_test.py     # uji cepat pipeline (subset kecil)
```

## 5. Artefak Hasil (diunduh dari Colab)
| File | Isi |
|---|---|
| `best.pt` | Bobot model terbaik (dipilih dari val split) |
| `best_scratch.pt` | Bobot baseline |
| `summary_overall.csv` | Metrik overall kedua model di test set |
| `per_class_test.csv` | Metrik per kelas (fokus Hatchback) |
| `results.png` | Kurva training (loss, mAP, precision, recall) |
| `PR_curve.png`, `F1_curve.png`, `confusion_matrix_normalized.png` | Kurva evaluasi |

## 6. Catatan & Keterbatasan
- Dataset berbasis CompCars (foto kendaraan), bukan sepenuhnya *dashcam road scene* — dibahas sebagai keterbatasan + saran pengembangan pada laporan.
- Dataset awal `Hatchback/` (554 foto, tanpa bbox) tidak dapat dipakai untuk metrik deteksi, sehingga digunakan hanya untuk **demo inferensi kualitatif**.
- AI generatif dipakai untuk penyusunan awal kode/laporan; seluruh angka metrik berasal dari eksekusi nyata dan diverifikasi manual.

## 7. Dashboard Web & Demo Inferensi
Situs statis (tanpa backend) berisi metrik, grafik, dan demo inferensi yang berjalan
**sepenuhnya di browser** via ONNX Runtime Web (WASM): https://nurulfir.github.io/deteksi_mobil_Yolov8n/

- Halaman: `index` (ringkasan), `evaluation` (per kelas + confusion matrix), `training` (kurva per epoch), `dataset`, `demo`.
- `model/yolov8n.onnx` diekspor dari `model/best.pt` (`python scripts/export_onnx.py`).
- Verifikasi paritas: algoritma letterbox+decode+NMS di JS dibandingkan dengan prediksi Ultralytics — **8/8 citra test IoU 1,000** (`scripts/verify_onnx.py`), plus uji end-to-end headless-browser.

**Jalankan lokal:**
```bash
python -m http.server 8000     # dari root repo, lalu buka http://127.0.0.1:8000/
```
