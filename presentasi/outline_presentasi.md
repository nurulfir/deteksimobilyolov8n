# Outline Presentasi — TIF701 Topik 10
**Deteksi Objek Kendaraan pada Citra dengan Fokus Hatchback (YOLOv8)**

> Format mengikuti ketentuan Bagian I: masalah → dataset → alasan pemilihan model → arsitektur → proses training → hasil evaluasi → demonstrasi inferensi → keterbatasan → pembagian kontribusi. Alokasi waktu disesuaikan dengan ketentuan dosen. Angka metrik `[ISI]` diambil dari `summary_overall.csv` / `per_class_test.csv` hasil Colab.

---

## Slide 1 — Sampul
- Judul, mata kuliah TIF701, nama dosen, nama & NIM 3 anggota (kontribusi singkat)

## Slide 2 — Masalah & Tujuan
- Latar: kebutuhan deteksi kendaraan otomatis untuk pengawasan & lalu lintas cerdas
- Rumusan masalah (3) — ringkas 1 kalimat masing-masing
- Ruang lingkup: citra statis 640×640, fokus metrik kelas **Hatchback**

## Slide 3 — Dataset
- Vehicle Body Style Dataset (Roboflow/CompCars), CC BY 4.0, 10.000 citra
- 12 kelas gaya bodi, **Hatchback = indeks 4** (590/166/81 box)
- Split 70/20/10 anti-leakage (per citra sumber); test tidak dipakai tuning
- Gambar: `distribusi_kelas.png` + `samples_bbox.png`

## Slide 4 — Alasan Pemilihan Model
- Object detection vs klasifikasi; one-stage vs two-stage
- **YOLOv8n**: CNN-based, ±3,2 jt parameter, mAP tinggi, cepat, dokumentasi lengkap, cocok GPU Colab gratis
- Transfer learning (bobot COCO) + baseline dari nol → mengukur kontribusinya

## Slide 5 — Arsitektur (diagram buatan sendiri)
- Gambar: `diagram_arsitektur_yolov8.png`
- Backbone CSPDarknet (C2f, SPPF) → Neck PAN-FPN → Head decoupled 3 skala
- Aktivasi SiLU; Loss = BCE + CIoU + DFL; Output → NMS

## Slide 6 — Alur Sistem & Skenario Eksperimen
- Gambar: `diagram_alur_sistem.png`
- Hyperparameter: SGD lr0=0.01, 50 epoch, batch 16, imgsz 640, seed 0, patience 20
- Lingkungan: Google Colab free GPU T4, PyTorch + Ultralytics 8.3

## Slide 7 — Proses Training
- Gambar: `results.png` (kurva loss & mAP)
- 2 skenario: utama (pretrained) vs baseline (scratch), konfigurasi identik
- Checkpoint = best.pt dari mAP **validasi** (bukan test)

## Slide 8 — Hasil Evaluasi (Test Set, 987 citra)
- **Tabel 1:** overall P, R, mAP@0.5, mAP@0.5:0.95 — utama vs baseline → `[ISI]`
- Highlight selisih transfer learning: `[ISI]` poin mAP

## Slide 9 — Fokus Kelas Hatchback
- **Tabel 2:** metrik Hatchback: P `[ISI]`, R `[ISI]`, mAP@0.5 `[ISI]`
- Gambar: `confusion_matrix_normalized.png` — kelas tertukar: `[ISI]`

## Slide 10 — Demonstrasi Inferensi
- Rekaman/layar: jalankan notebook → prediksi 8 citra test (sel 8a)
- Galeri Hatchback (sel 8b): contoh kotak & confidence `[ISI]`
- Tunjukkan perintah: buka notebook → Run All → `artifacts.zip`

## Slide 11 — Analisis, Keterbatasan & Pengembangan
- Kekuatan: pipeline reproducible, transfer learning efektif `[ISI]`, metrik hatchback `[ISI]`
- Keterbatasan: CompCars bukan citra jalan multi-kendaraan; ambiguitas hatchback/wagon/crossover; single-object; GPU terbatas
- Pengembangan: dataset road scene lokal, YOLOv8s, tracking video, edge deployment

## Slide 12 — Pembagian Kontribusi & Penutup
- Tabel 3 anggota: peran + bagian laporan + bukti kontribusi (dari Lampiran C laporan)
- Pernyataan: metrik dari eksekusi nyata; bantuan AI diverifikasi (Bagian 5.6 laporan)
- Q&A

---

### Catatan penyaji
- Siap menjawab pertanyaan konsep: **IoU, mAP, PR curve, fungsi C2f/PAN-FPN, CIoU+DFL, kenapa split test dijaga, kenapa recall/precision bisa rendah**.
- Siap menunjukkan kode di notebook (sel training & evaluasi) dan `README.md`.
- Setiap anggota minimal menguasai satu bagian: Anggota 1 (masalah/teori), Anggota 2 (dataset), Anggota 3 (model/evaluasi), plus integrasi bersama.
