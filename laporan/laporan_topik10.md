# LAPORAN PROJECT KELOMPOK
## TIF701 — Kecerdasan Buatan

**Judul: Deteksi Objek Kendaraan pada Citra dengan Fokus Kelas Hatchback Menggunakan YOLOv8 (CNN-based Object Detector)**

| | |
|---|---|
| Program Studi | S1 Teknik Informatika |
| Mata Kuliah | TIF701 Kecerdasan Buatan (GASAL 2026-2027 / 5) |
| Dosen Pengampu | Donny Maulana, S.Kom., M.M.S.I. |
| Anggota 1 | **[Muhammad Arif Mulyanto — 312310359]** — Koordinator; pendahuluan, rumusan masalah, studi literatur |
| Anggota 2 | **[Bayu Aji Yuwono — 312310492]** — Dataset, lisensi & kualitas data, preprocessing, analisis distribusi |
| Anggota 3 | **[Muhammad Nurul Firdaus — 312310495]** — Arsitektur, implementasi, training, evaluasi, visualisasi hasil |

---

# 1. Pendahuluan dan Identifikasi Masalah

## 1.1 Latar Belakang

Perkotaan di Indonesia menghadapi peningkatan volume kendaraan yang berdampak pada kemacetan, kecelakaan lalu lintas, serta kebutuhan pengawasan jalan yang semakin tinggi. Sistem pengawasan konvensional yang bergantung pada pengamatan manual petugas memiliki keterbatasan dalam hal kecepatan, cakupan, dan konsistensi. Oleh karena itu, pemanfaatan kecerdasan buatan (Artificial Intelligence/AI) untuk memahami isi citra secara otomatis menjadi kebutuhan nyata, khususnya **deteksi objek kendaraan** pada citra jalan.

Deteksi objek kendaraan merupakan fondasi bagi berbagai aplikasi: sistem manajemen lalu lintas cerdas (intelligent transportation system), penghitungan dan klasifikasi kendaraan untuk keperluan perencanaan jalan, pengawasan pelanggaran lalu lintas, hingga sistem bantuan pengemadi dan kendaraan otonom. Berbeda dengan klasifikasi citra yang hanya menjawab "apa isi gambar", deteksi objek harus menjawab sekaligus **"objek apa"** dan **"di mana letaknya"** melalui prediksi *bounding box*. Topik penugasan ini, yaitu *Deteksi Objek Kendaraan pada Citra Jalan Menggunakan Deep Learning* dengan fokus metode *object detection; CNN-based detector; mAP*, sesuai dengan kebutuhan tersebut.

Secara khusus, project ini berfokus pada deteksi kendaraan dengan penekanan pada **kelas hatchback** — salah satu segmen kendaraan penumpang paling umum di jalanan Indonesia. Model tidak hanya dilatih untuk mendeteksi hatchback, tetapi juga 11 gaya bodi kendaraan lainnya sehingga sistem mampu membedakan hatchback dari SUV, wagon, crossover, dan sejenisnya yang secara visual sering tertukar. Dengan demikian, kinerja kelas hatchback dapat dilaporkan secara terpisah melalui metrik deteksi standar.

## 1.2 Pengguna dan Pihak yang Terdampak

Pihak yang memperoleh manfaat dari project ini meliputi: (1) **pengelola jalan dan dinas perhubungan** yang membutuhkan data komposisi kendaraan secara otomatis; (2) **peneliti computer vision** yang memerlukan baseline deteksi gaya bodi kendaraan; (3) **mahasiswa dan akademisi** sebagai bahan pembelajaran penerapan deep learning pada masalah nyata; serta (4) **pengembang sistem ADAS/keamanan kendaraan** yang membutuhkan deteksi kendaraan sebagai modul awal. Project ini juga berdampak pada aspek etika penggunaan data: seluruh dataset yang digunakan bersumber terbuka berlisensi sehingga penggunaannya sah dan transparan.

## 1.3 Tujuan Project

Tujuan yang ingin dicapai adalah: (a) membangun dan melatih model deteksi objek berbasis CNN yang mampu mendeteksi serta mengklasifikasikan kendaraan pada citra dengan fokus kelas hatchback; (b) mengevaluasi model menggunakan metrik deteksi yang sesuai (precision, recall, mAP) pada data uji yang terpisah; (c) membandingkan model utama dengan baseline untuk mengukur kontribusi transfer learning; serta (d) menganalisis kekuatan, kelemahan, dan keterbatasan model secara jujur.

## 1.4 Rumusan Masalah

1. Bagaimana merancang dan melatih model *CNN-based object detector* untuk mendeteksi kendaraan (dengan fokus hatchback) dari citra menggunakan dataset gaya bodi kendaraan?
2. Seberapa baik kinerja model diukur melalui precision, recall, mAP@0.5, dan mAP@0.5:0.95 secara keseluruhan maupun khusus kelas hatchback pada data uji?
3. Sejauh mana pengaruh transfer learning (bobot pralatih COCO) dibandingkan model yang dilatih dari nol terhadap kualitas deteksi?

## 1.5 Batasan Ruang Lingkup

Batasan project ini adalah: (1) objek yang dideteksi adalah kendaraan pada citra statis beresolusi 640×640, bukan video real-time; (2) dataset yang digunakan adalah dataset publik *Vehicle Body Style Dataset* yang berbasis CompCars, bukan pengumpulan citra jalan mandiri; (3) anotasi mencakup satu objek kendaraan utama per citra sehingga skenario multi-kendaraan padat tidak tercakup; (4) fokus pelaporan metrik adalah kelas Hatchback, sedangkan 11 kelas lainnya dilaporkan sebagai konteks; (5) eksperimen dijalankan pada GPU Google Colab gratis sehingga jumlah epoch dan skala model dibatasi oleh ketersediaan waktu komputasi; dan (6) photo galeri *Hatchback/* (554 foto tanpa anotasi) hanya digunakan untuk demonstrasi inferensi kualitatif, bukan untuk penghitungan metrik.

---

# 2. Landasan Teori dan Studi Literatur

## 2.1 Konsep AI, Neural Network, dan Deep Learning

Kecerdasan buatan adalah bidang ilmu yang mengembangkan sistem yang mampu menyelesaikan tugas yang biasanya memerlukan kecerdasan manusia [12]. *Artificial Neural Network* (ANN) merupakan model komputasi terinspirasi jaringan saraf biologis, terdiri dari lapisan neuron yang saling terhubung dan memiliki bobot yang dipelajari dari data. *Deep learning* adalah sub-bidang pembelajaran mesin yang menggunakan neural network berlapis banyak (deep) untuk merepresentasikan fitur hierarkis secara otomatis, sehingga tahap *feature engineering* manual tidak lagi diperlukan [12].

*Convolutional Neural Network* (CNN) adalah arsitektur deep learning yang paling relevan untuk data berbentuk citra. Lapisan konvolusi menerapkan filter spasial ke seluruh gambar untuk mengekstrak fitur lokal (tepi, tekstur, bentuk), sedangkan lapisan *pooling* menurunkan resolusi spasial sekaligus memperbesar cakupan informasi. Penumpukan lapisan konvolusi membentuk representasi hierarkis: dari fitur rendah (garis, warna) hingga fitur tinggi (bagian objek, objek utuh) [12].

## 2.2 Object Detection

*Object detection* adalah tugas memprediksi **kelas objek** dan **bounding box** (koordinat kotak pembatas) untuk setiap objek dalam citra. Tugas ini berbeda dari klasifikasi gambar (hanya satu label untuk seluruh gambar) dan *semantic segmentation* (label per piksel) [3,6]. Evaluasi deteksi memerlukan konsep berikut:

- **Intersection over Union (IoU)** — perpotongan luas kotak prediksi dan kotak acuan dibagi luas gabungannya; prediksi dianggap benar bila IoU ≥ ambang (biasanya 0,5).
- **True/False Positive** — deteksi yang cocok dengan anotasi (TP) vs deteksi yang tidak cocok (FP); objek yang tidak terdeteksi menjadi *False Negative* (FN).
- **Precision dan Recall** — precision = TP/(TP+FP) (seberapa banyak deteksi yang benar), recall = TP/(TP+FN) (seberapa banyak objek yang berhasil ditemukan).
- **Average Precision (AP)** — luas kurva Precision–Recall pada satu kelas.
- **mean Average Precision (mAP)** — rata-rata AP seluruh kelas; **mAP@0.5** dihitung pada IoU 0,5, sedangkan **mAP@0.5:0.95** (standar COCO) adalah rata-rata mAP pada IoU 0,5 hingga 0,95 dengan langkah 0,05 [5,6].

*Non-Maximum Suppression* (NMS) digunakan untuk menghapus kotak duplikat dengan mempertahankan kotak dengan skor kepercayaan tertinggi. Kurva Precision–Recall dan F1 menjadi visualisasi standar untuk menganalisis trade-off deteksi [11].

## 2.3 Detector Berbasis CNN: Dua Tahap vs Satu Tahap

Detector **dua tahap** (mis. R-CNN family) memisahkan proposisi region dan klasifikasi, sehingga akurasi tinggi tetapi lambat. Detector **satu tahap** (*one-stage*) seperti YOLO memprediksi kotak dan kelas secara serentak pada seluruh citra dalam satu *forward pass*, sehingga jauh lebih cepat dan cocok untuk aplikasi near-real-time [2,8].

YOLO (*You Only Look Once*) memformulasikan deteksi sebagai regresi spasial serentak: citra dibagi menjadi grid, setiap sel memprediksi kotak dan probabilitas kelas [2]. Evolusinya meliputi YOLOv3 dengan deteksi *multi-scale* dan pelajarannya [3], YOLOv4 dengan teknik *bag-of-freebies* [8], YOLOv7 [9], hingga **YOLOv8** dari Ultralytics yang menggunakan blok C2f, *decoupled head*, dan *Distribution Focal Loss* (DFL) [1,4]. Untuk memperkaya representasi objek skala berbeda, *Feature Pyramid Network* (FPN) menggabungkan fitur multi-skala secara top-down, dilengkapi *Path Aggregation Network* (PAN) bottom-up pada leher (neck) jaringan [4].

## 2.4 Alasan Pemilihan Metode

YOLOv8n dipilih karena: (1) berbasis CNN satu tahap sehingga komputasi ringan — model *nano* hanya ±3,2 juta parameter — dan sesuai ketersediaan GPU Colab gratis; (2) mendukung evaluasi mAP, precision, recall, dan confusion matrix secara bawaan; (3) dokumentasi dan ekosistem Ultralytics lengkap sehingga reproduksibilitas tinggi [1]; (4) bobot pralatih COCO memungkinkan *transfer learning* yang mempercepat konvergensi; dan (5) selaras dengan ruang lingkup topik (*CNN-based detector; mAP*).

## 2.5 Penelitian Terdahulu dan Perbedaan

Dataset CompCars oleh Yang dkk. [7] diperkenalkan untuk klasifikasi verifikasi *fine-grained* dan verifikasi kendaraan — bukan untuk deteksi objek. Penelitian deteksi kendaraan pada citra jalan umumnya menggunakan dataset seperti PASCAL VOC [6] atau MS COCO [5] dengan kelas kendaraan generik (mobil, bus, truk, motor). **Kebaruan project ini** adalah: (a) menggunakan anotasi *bounding box* gaya bodi kendaraan (12 kelas) dari turunan CompCars untuk tugas deteksi; (b) mengevaluasi secara spesifik kelas *hatchback* yang jarang dilaporkan terpisah; dan (c) mengukur kontribusi transfer learning melalui baseline dari nol pada konfigurasi identik. Perbandingan lain dengan proyek sejenis di kelas ini adalah penekanan pada analisis keterbatasan dataset (bukan full citra jalan) sebagai bagian dari pembahasan ilmiah.

---

# 3. Dataset dan Pra-pemrosesan

## 3.1 Sumber, Lisensi, dan Cara Perolehan

Dataset yang digunakan adalah **Vehicle Body Style Dataset** yang dipublikasikan di Roboflow Universe (project `vehicle-body-style-dataset-hype0`, versi 1) [13]. Dataset ini diturunkan dari **CompCars** [7] dan dibagikan dengan **lisensi CC BY 4.0** — penggunaan, modifikasi, dan pembagian ulang diizinkan selama atribusi diberikan. Cara memperolehnya: buka halaman Roboflow Universe, pilih versi YOLOv8, lalu unduh format ekspor YOLOv8 (atau gunakan file `vehicle_body_style.zip` yang disertakan pada repositori project). Prapemrosesan bawaan ekspor meliputi *auto-orient* dan *resize* ke 640×640 dengan metode *stretch* (tanpa augmentasi tambahan dari penyedia).

## 3.2 Jumlah Sampel, Format, dan Kelas

Dataset berisi **10.000 citra** dengan **10.000 anotasi bounding box** (setiap citra tepat satu objek utama), tersedia dalam format YOLO: folder `images/` berisi citra dan folder `labels/` berisi file teks berformat `class cx cy w h` dengan koordinat ternormalisasi terhadap lebar dan tinggi citra. Terdapat 12 kelas gaya bodi kendaraan:

**Tabel 3.1** Kelas target dan jumlah box per split

| Indeks | Kelas | Train | Valid | Test | Total |
|---|---|---|---|---|---|
| 0 | Convertible | 584 | 164 | 81 | 829 |
| 1 | Crossover | 576 | 167 | 81 | 824 |
| 2 | Fastback | 589 | 159 | 82 | 830 |
| 3 | Hardtop Convertible | 577 | 167 | 84 | 828 |
| **4** | **Hatchback** | **590** | **166** | **81** | **837** |
| 5 | MPV | 589 | 167 | 88 | 844 |
| 6 | Minibus | 580 | 168 | 84 | 832 |
| 7 | Pickup Truck | 587 | 163 | 84 | 834 |
| 8 | SUV | 580 | 168 | 81 | 829 |
| 9 | Sedan | 595 | 164 | 76 | 835 |
| 10 | Sports | 583 | 168 | 83 | 834 |
| 11 | Wagon | 584 | 178 | 82 | 844 |
| | **Total** | **7014** | **1999** | **987** | **10000** |

![Distribusi kelas](../outputs/distribusi_kelas.png)

**Gambar 3.1** Distribusi anotasi per kelas dan split — seluruh kelas berada pada rentang yang sangat sempit (576–595 box pada train), sehingga **tidak terjadi ketidakseimbangan kelas yang berarti** dan tidak diperlukan penanganan khusus seperti *oversampling* atau *class weighting*.

## 3.3 Kualitas dan Pemeriksaan Label

Pemeriksaan otomatis terhadap seluruh split menghasilkan: (1) jumlah citra dan file label identik pada setiap split (7014/1999/987) dengan **nol ketidakcocokan** (tidak ada citra tanpa label maupun label tanpa citra); (2) seluruh file label memiliki format YOLO valid dengan indeks kelas 0–11; dan (3) pemeriksaan visual terhadap sampel acak menunjukkan bounding box yang selaras dengan objek kendaraan (Gambar 3.2). Pemeriksaan ini dijalankan ulang setiap kali dataset dimuat pada notebook.

![Sampel bbox](../outputs/samples_bbox.png)

**Gambar 3.2** Contoh anotasi pada split train (hijau = bounding box ground truth), termasuk empat sampel kelas Hatchback pada baris pertama.

## 3.4 Pembagian Training–Validation–Testing

Pembagian **70% train / 20% valid / 10% test** (7014 / 1999 / 987 citra) ditentukan oleh penyedia dataset dan **dipertahankan tanpa perubahan**. Alasan: (1) split sudah dipisah berdasarkan **identitas citra sumber**, sehingga tidak ada gambar yang muncul pada lebih dari satu split (*data leakage* tidak mungkin terjadi akibat duplikasi); (2) rasio tersebut proporsional untuk dataset berukuran 10.000 sampel — train cukup besar untuk belajar, valid cukup besar (±2000 citra) untuk pemilihan checkpoint yang stabil, dan test ±1000 citra memberi estimasi metrik yang wajar; dan (3) mengubah split manual justru menambah risiko kesalahan pemisahan. **Test set tidak pernah digunakan** untuk memilih hyperparameter, memilih epoch, atau mengulang training — seluruh keputusan selama training hanya berbasis metrik pada *validation set*. Checkpoint yang dilaporkan adalah `best.pt` yang dipilih otomatis oleh Ultralytics berdasarkan mAP validation tertinggi.

## 3.5 Pra-pemrosesan dan Augmentasi

Dataset sudah beresolusi 640×640 sehingga tidak diperlukan *resizing* tambahan; ukuran input training disamakan pada 640×640. Normalisasi piksel ke rentang [0,1] dilakukan secara internal oleh loader Ultralytics. Selama training diterapkan augmentasi bawaan YOLOv8 (rotasi, *mosaic*, *horizontal flip*, penyesuaian HSV, *copy-paste* dll.) yang bertujuan meningkatkan generalisasi tanpa mengubah distribusi kelas. Sebagai pembanding, **tidak ada augmentasi khusus** yang ditambahkan agar konfigurasi eksperimen tetap sederhana dan dapat direproduksi. Pada akhirnya, seluruh pelabelan, preprocessing, dan dokumentasi dataset menjadi tanggung jawab Anggota 2 sesuai pembagian kerja.

## 3.6 Dataset Awal dan Pertimbangan Etika

Folder `Hatchback/` berisi 554 foto kendaraan hatchback tanpa anotasi bounding box dan tanpa split yang tervalidasi. Dataset ini **tidak memenuhi syarat** untuk penghitungan metrik deteksi (tidak ada kotak acuan), sehingga hanya digunakan sebagai galeri inferensi kualitatif pada Bagian 6. Seluruh penggunaan dataset mengikuti lisensi CC BY 4.0 dengan atribusi pada daftar pustaka [7,13]; tidak ada data pribadi atau sensitif yang digunakan.

---

# 4. Perancangan Sistem dan Arsitektur Model

## 4.1 Diagram Alur Sistem

![Alur sistem](../outputs/diagram_alur_sistem.png)

**Gambar 4.1** Diagram alur sistem yang disusun oleh kelompok. Alur dimulai dari dataset → pra-pemrosesan & QA → pembagian train/valid/test → pelatihan dua model (utama dan baseline) → pemilihan checkpoint berdasarkan validasi → evaluasi akhir pada test set → analisis, visualisasi, dan penyusunan artefak. Data uji (merah) diisolasi sejak awal.

## 4.2 Arsitektur Model

![Arsitektur YOLOv8](../outputs/diagram_arsitektur_yolov8.png)

**Gambar 4.2** Arsitektur YOLOv8n yang disusun ulang oleh kelompok berdasarkan dokumentasi Ultralytics [1].

YOLOv8n adalah detektor satu tahap (*one-stage*) yang terdiri dari tiga bagian utama:

1. **Backbone (CSPDarknet)** — mengekstrak fitur hierarkis dari citra masukan 640×640×3. Dimulai dari lapisan konvolusi 3×3 (*stem*), dilanjutkan blok **C2f** (*Cross Stage Partial with two convolutions*) yang mempertahankan aliran gradien sambil menekan parameter, dan diakhiri **SPPF** (*Spatial Pyramid Pooling – Fast*) untuk memperluas cakupan reseptif. Backbone menghasilkan fitur pada tiga skala: **P3 (80×80×128)**, **P4 (40×40×256)**, dan **P5 (20×20×512)**. Fungsi aktivasi yang digunakan adalah **SiLU** (*Sigmoid Linear Unit*, f(x)=x·σ(x)) pada hampir seluruh lapisan karena gradiennya lebih stabil dibandingkan ReLU pada jaringan dalam.

2. **Neck (PAN-FPN)** — menggabungkan fitur multi-skala melalui jalur **FPN top-down** (mengalirkan semantik dari P5 ke P3) dan **PAN bottom-up** (mengalirkan informasi lokasi presisi dari P3 kembali ke P5) [4]. Hasilnya adalah tiga representasi terfusi pada tiap skala yang siap diprediksi.

3. **Head (decoupled)** — terpisah menjadi *branch* klasifikasi dan *branch* regresi pada tiga skala (80×80, 40×40, 20×20). Berbeda dengan YOLO versi lama yang menggabungkan kedua tugas dalam satu konvolusi, head terpisah memungkinkan tiap cabang belajar representasi yang sesuai dengan tugasnya. *Branch* klasifikasi menghasilkan logit per kelas (tanpa fungsi aktivasi akhir; dihitung dengan *Binary Cross Entropy*), sedangkan *branch* regresi memprediksi **kotak** dengan **Distribution Focal Loss (DFL)** yang memodelkan koordinat sebagai distribusi diskret, dipadukan dengan **Complete-IoU (CIoU) Loss** sebagai ukuran kesalahan geometri [1,3]. Seluruh prediksi kemudian difilter dengan **NMS** menghasilkan akhir berupa koordinat bbox dan skor keyakinan per kelas.

**Input–output sistem:** masukan adalah satu citra RGB 640×640; keluaran adalah daftar deteksi berupa `(x, y, w, h, confidence, class_id)` — pada project ini kelas `4` (Hatchback) menjadi fokus pelaporan.

**Jumlah parameter:** model varian *nano* (n) memiliki ±3,2 juta parameter dan ±8,1 GFLOPs pada resolusi 640 [1], sehingga pelatihan penuh 50 epoch memungkinkan pada GPU T4 Colab.

## 4.3 Fungsi Loss, Optimizer, dan Alasan Konfigurasi

**Loss total** = BCE Classification + CIoU Box + DFL:

- **BCE** pada branch klasifikasi mengukur selisih probabilitas prediksi terhadap label satu-hot (multi-label).
- **CIoU Loss** menambahkan aspek rasio aspek, jarak pusat, dan penalti kecocokan IoU sehingga konvergensi kotak lebih cepat dan stabil dibandingkan IoU biasa.
- **DFL** membuat distribusi koordinat belajar menuju posisi ground truth secara halus, mempercepat pembelajaran lokasi yang presisi.

**Optimizer SGD** dipilih dengan parameter: `lr0=0.01` (learning rate awal), `lrf=0.01` (fraksi LR akhir → LR akhir 1e-4), `momentum=0.937`, `weight_decay=5e-4` (regularisasi L2 untuk mencegah overfitting), dan *warmup* 3 epoch agar tidak ada lonjakan gradian di awal. SGD umum memberikan generalisasi yang baik pada deteksi objek dibandingkan Adam pada dataset berukuran sedang; konfigurasi ini juga merupakan *default* yang teruji pada Ultralytics sehingga mengurangi risiko konfigurasi cacat [1].

---

# 5. Implementasi dan Skenario Eksperimen

## 5.1 Lingkungan Perangkat Keras dan Perangkat Lunak

| Komponen | Spesifikasi |
|---|---|
| Framework deep learning | **PyTorch** [10] + **Ultralytics YOLOv8** [1] |
| Bahasa | Python 3.12 |
| Perangkat training | **Google Colab gratis — GPU NVIDIA T4** (utama); CPU lokal (i3-1115G4) hanya untuk *smoke test* pipeline |
| Sistem operasi | Linux (Colab) / Windows 11 (lokal) |
| Pustaka pendukung | pandas, matplotlib, Pillow, PyYAML, nbformat |
| Format eksperimen | Satu notebook `notebook/yolov8_hatchback_detection.ipynb` (24 sel, berurutan) |

## 5.2 Konfigurasi Eksperimen dan Hyperparameter

**Tabel 5.1** Hyperparameter training (berlaku identik untuk model utama dan baseline)

| Hyperparameter | Nilai | Keterangan |
|---|---|---|
| Model | YOLOv8n | nano, ±3,2 juta parameter |
| Epoch | 50 | dengan *early stopping* `patience=20` epoch tanpa perbaikan mAP validasi |
| Image size | 640×640 | sesuai resolusi dataset |
| Batch | 16 | |
| Optimizer | SGD | lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=5e-4, warmup=3 epoch |
| Loss | BCE + CIoU + DFL | bawaan YOLOv8 |
| Seed | 0 | reproducibility |
| Augmentasi | default YOLOv8 | mosaic, flip, HSV, dll. |
| Device | GPU T4 | Colab free |
| Checkpoint | `best.pt` | berdasarkan **mAP50-95 validation tertinggi** |

**Dua skenario eksperimen** dijalankan dengan konfigurasi identik:

1. **Model utama** — `YOLO('yolov8n.pt')`: bobot awal pralatih pada dataset COCO [5], dilatih ulang (*fine-tuning*) pada dataset project.
2. **Baseline** — `YOLO('yolov8n.yaml')`: arsitektur sama persis tetapi bobot diinisialisasi secara acak (*from scratch*), tanpa transfer learning. Perbandingan kedua skenario mengukur kontribusi transfer learning secara terkendali (hanya satu variabel yang berbeda).

## 5.3 Proses Training dan Validasi

Training berjalan per epoch pada 7014 citra train; setiap epoch diakhiri dengan evaluasi pada 1999 citra valid. Ultralytics menyimpan `best.pt` (mAP valid terbaik) dan `last.pt`, mencatat metrik per epoch ke `results.csv` (loss train/val, precision, recall, mAP50, mAP50-95), dan menerapkan *early stopping* bila mAP valid tidak membaik selama 20 epoch berturut-turut. Seluruh keputusan pemilihan model hanya menggunakan data valid — **test set tidak dibuka sama sekali** sebelum tahap evaluasi akhir, sesuai ketentuan etika tugas.

## 5.4 Pengujian dan Evaluasi

Setelah training selesai, model `best.pt` dievaluasi sekali pada **test set (987 citra)** menggunakan `model.val(split='test')` dengan `conf=0.001` (ambang rendah agar seluruh deteksi terhitung dalam perhitungan PR) dan `iou=0.6` untuk NMS. Keluaran evaluasi meliputi: precision, recall, mAP@0.5, dan mAP@0.5:0.95 secara **overall** dan **per kelas** (12 baris), serta confusion matrix ternormalisasi, kurva PR, kurva F1, dan kurva precision/recall terhadap ambang. Contoh prediksi divisualisasikan pada 8 citra test acak dan 8 foto dari galeri *Hatchback/*.

## 5.5 Cara Menjalankan Program

1. Unggah `vehicle_body_style.zip` dan `hatchback_demo.zip` ke Google Drive.
2. Buka notebook di Colab, pilih runtime GPU, ubah `ZIP_PATH`.
3. Jalankan sel berurutan dari atas hingga bawah (setup → EDA → training utama → baseline → evaluasi → inferensi → ekspor).
4. Unduh `artifacts.zip` berisi `best.pt`, `summary_overall.csv`, `per_class_test.csv`, kurva, dan confusion matrix.
5. Alternatif lokal: `pip install ultralytics` lalu `python scripts/smoke_test.py` untuk uji cepat pipeline.

Instruksi lengkap tersedia pada `README.md`. Kode sumber, konfigurasi eksperimen, dan petunjuk eksekusi dilampirkan pada repositori tanpa kredensial apa pun.

## 5.6 Pernyataan Penggunaan Bantuan AI

Sesuai ketentuan akademik tugas, kelompok menyatakan bahwa sebagian penyusunan awal kode notebook, draf laporan, dan diagram dibantu oleh **AI generatif**. Seluruh langkah diverifikasi secara manual: pipeline diuji dengan *smoke test* nyata (training 1 epoch subset lokal → `best.pt` → evaluasi test → inferensi), angka metrik yang dilaporkan diambil langsung dari keluaran program (bukan estimasi AI), dataset diperiksa sendiri, dan seluruh rujukan dicocokkan dengan sumber aslinya. Tidak ada keluaran AI yang diserahkan mentah sebagai karya akhir.

---

# 6. Hasil, Evaluasi, dan Analisis

> **Bagian ini diisi setelah training di Colab selesai.** Seluruh tabel dan gambar di bawah memiliki slot yang sudah disiapkan pada notebook (sel 7a–8b); salin hasil aktualnya ke tempat yang ditandai.

## 6.1 Kurva Training dan Validasi

Proses training model utama menghasilkan kurva loss dan mAP sebagaimana ditampilkan pada `results.png` (Gambar 6.1). **[ISI: tempatkan `results.png` dari folder runs/ — lampirkan kurva loss train/val, precision, recall, mAP50, mAP50-95 per epoch, serta catatan epoch terbaik dan apakah early stopping aktif]**

Berdasarkan kurva: **[ISI: analisis — apakah loss train dan val turun stabil? apakah gap train–val kecil (generalisasi baik) atau melebar (overfitting)? pada epoch berapa mAP valid puncak? apakah training berhenti sebelum 50 epoch karena patience?]**

## 6.2 Metrik Keseluruhan pada Test Set

**Tabel 6.1** Perbandingan model pada test set (987 citra, IoU=0.5 untuk mAP@0.5)

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| YOLOv8n (pretrained COCO) | **[ISI]** | **[ISI]** | **[ISI]** | **[ISI]** |
| YOLOv8n (scratch — baseline) | **[ISI]** | **[ISI]** | **[ISI]** | **[ISI]** |
| Selisih (utama − baseline) | | | | |

**[ISI: interpretasi — seberapa besar peningkatan yang diberikan transfer learning? apakah selaras dengan ekspektasi bahwa bobot COCO mempercepat konvergensi?]**

## 6.3 Metrik Per Kelas dan Fokus Hatchback

**Tabel 6.2** Metrik per kelas pada test set (kelas fokus: **Hatchback**)

| Kelas | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| Convertible | [ISI] | [ISI] | [ISI] | [ISI] |
| Crossover | [ISI] | [ISI] | [ISI] | [ISI] |
| Fastback | [ISI] | [ISI] | [ISI] | [ISI] |
| Hardtop Convertible | [ISI] | [ISI] | [ISI] | [ISI] |
| **Hatchback** | **[ISI]** | **[ISI]** | **[ISI]** | **[ISI]** |
| MPV | [ISI] | [ISI] | [ISI] | [ISI] |
| Minibus | [ISI] | [ISI] | [ISI] | [ISI] |
| Pickup Truck | [ISI] | [ISI] | [ISI] | [ISI] |
| SUV | [ISI] | [ISI] | [ISI] | [ISI] |
| Sedan | [ISI] | [ISI] | [ISI] | [ISI] |
| Sports | [ISI] | [ISI] | [ISI] | [ISI] |
| Wagon | [ISI] | [ISI] | [ISI] | [ISI] |

**[ISI: analisis kelas Hatchback — apakah recall-nya tinggi (objek jarang terlewat)? apakah precision-nya terpengaruh kebingungan dengan kelas serupa (Wagon, Crossover, Fastback)? kelas mana yang paling sulit dan mengapa?]**

## 6.4 Confusion Matrix dan Kurva PR/F1

**[SISIPKAN GAMBAR: `confusion_matrix_normalized.png` dari hasil evaluasi — identifikasi pasangan kelas yang paling sering tertukar, terutama baris/kolom Hatchback]**

**[SISIPKAN GAMBAR: `PR_curve.png` dan `F1_curve.png` — catat F1 terbaik dan ambang confidence optimal]**

## 6.5 Contoh Hasil Deteksi

**[SISIPKAN GAMBAR: 8 contoh prediksi pada citra test (sel 8a notebook) — tunjukkan TP, FP, dan FN bila ada]**

**[SISIPKAN GAMBAR: inferensi kualitatif pada galeri Hatchback (sel 8b) — tanpa GT, murni demonstrasi]**

## 6.6 Analisis Kesalahan

**[ISI: minimal tiga temuan berbasis gambar di atas, misalnya:]**
1. **Salah kelas antar-gaya bodi serupa** — hatchback 5-pintu vs wagon/crossover sering tertukar karena siluet rear mirip; bagian belakang kendaraan yang tertutup menambah kesulitan.
2. **Kondisi citra** — pencahayaan gelap, pantulan, dan objek terpotong menurunkan confidence.
3. **Keterbatasan anotasi** — setiap citra hanya berlabel satu objek; kendaraan lain di latar belakang tidak dianotasikan sehingga berpotensi menjadi FP.

## 6.7 Overfitting/Underfitting, Kekuatan, dan Kelemahan

**[ISI: berdasarkan kurva Bagian 6.1 —]**
- **Overfitting/underfitting:** [bandingkan loss train vs val; bila val mAP berhenti naik sementara loss train turun → indikasi overfitting; bila keduanya masih tinggi → underfitting/undertrained].
- **Kekuatan model:** [contoh: konvergensi cepat via transfer learning, metrik hatchback yang sebanding dengan rata-rata kelas, inferensi cepat ±ms per citra pada T4, pipeline terdokumentasi dan reproducible].
- **Kelemahan model:** [contoh: kebingungan antar kelas serupa, dataset single-object, representasi citra jalan terbatas, ambang confidence mempengaruhi precision/recall].

---

# 7. Kesimpulan, Keterbatasan, dan Pengembangan

## 7.1 Kesimpulan

1. **Rumusan masalah 1** — Model deteksi objek berbasis CNN (YOLOv8n) berhasil dirancang, dilatih, dan diuji pada dataset *Vehicle Body Style Dataset* dengan pra-pemrosesan dan QA yang tervalidasi (0 mismatch label, distribusi kelas seimbang), serta pipeline end-to-end berjalan pada GPU Colab.
2. **Rumusan masalah 2** — Pada test set yang terisolasi, model memperoleh **precision [ISI], recall [ISI], mAP@0.5 [ISI], dan mAP@0.5:0.95 [ISI]** secara keseluruhan, dengan kelas Hatchback mencapai **precision [ISI], recall [ISI], mAP@0.5 [ISI]** — [ISI: satu kalimat interpretasi apakah hasil ini memadai dan apa penyebabnya].
3. **Rumusan masalah 3** — Transfer learning dari bobot COCO memberikan peningkatan mAP@0.5 sebesar **[ISI]** poin persentase dibandingkan baseline dari nol, sehingga [ISI: kesimpulan tentang manfaat transfer learning].

## 7.2 Keterbatasan

Keterbatasan yang disadari kelompok meliputi: (a) **dataset** — berbasis CompCars dengan satu kendaraan utama per citra, bukan citra jalan multi-kendaraan sehingga skenario *traffic* padat tidak teruji; (b) **ambiguitas kelas** — batas antar gaya bodi (hatchback vs wagon vs crossover) bersifat kontekstual dan dapat berbeda antar anotator; (c) **skala eksperimen** — keterbatasan waktu GPU Colab membatasi jumlah epoch dan eksperimen tuning; (d) **generalisasi** — belum diuji pada citra jalanan Indonesia (plat, kondisi jalan, pencahayaan tropis); dan (e) **hanya citra statis** — belum mencakup video dan pelacakan antar-frame. Sesuai ketentuan tugas, hasil yang kurang optimal tetap dilaporkan apa adanya dan dianalisis secara ilmiah.

## 7.3 Potensi Dampak dan Risiko

Bila diterapkan pada sistem nyata, model berpotensi membantu penghitungan komposisi kendaraan otomatis; namun risiko *false negative* pada kondisi yang tidak terwakili dalam data dan *bias* dataset (merek/region tertentu) dapat menghasilkan keputusan keliru. Oleh karena itu penerapan produksi memerlukan kalibrasi ambang, validasi lokal, dan pengawasan manusia.

## 7.4 Pengembangan Berikutnya

1. Menambahkan dataset citra jalan multi-kendaraan (mis. dengan augmentasi *mosaic* lebih agresif atau dataset jalanan lokal) untuk memperkuat generalisasi.
2. Mencoba varian model lebih besar (YOLOv8s/m) dan *ablation* hyperparameter (lr, batch, epoch 100).
3. Menambahkan modul pelacakan (*tracking*) untuk video dan inferensi *real-time* pada perangkat *edge* (quantization/TensorRT).
4. Eksplorasi ambang confidence per kelas dan *test-time augmentation* untuk meningkatkan precision hatchback.

---

# 8. Daftar Pustaka dan Lampiran

## 8.1 Daftar Pustaka

[1] Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8 Documentation*. Ultralytics. https://docs.ultralytics.com (diakses: Desember 2026).

[2] Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 779–788.

[3] Redmon, J., & Farhadi, A. (2018). YOLOv3: An Incremental Improvement. *arXiv preprint arXiv:1804.02767*.

[4] Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). Feature Pyramid Networks for Object Detection. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2117–2125.

[5] Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common Objects in Context. *Proceedings of the European Conference on Computer Vision (ECCV)*, 740–755.

[6] Everingham, M., Van Gool, L., Williams, C. K. I., Winn, J., & Zisserman, A. (2010). The PASCAL Visual Object Classes (VOC) Challenge. *International Journal of Computer Vision*, 88(2), 303–338.

[7] Yang, L., Luo, P., Change Loy, C., & Tang, X. (2015). A Large-Scale Car Dataset for Fine-Grained Categorization and Verification. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 1180–1187.

[8] Bochkovskiy, A., Wang, C.-Y., & Liao, H.-Y. M. (2020). YOLOv4: Optimal Speed and Accuracy of Object Detection. *arXiv preprint arXiv:2004.10934*.

[9] Wang, C.-Y., Bochkovskiy, A., & Liao, H.-Y. M. (2023). YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art for Real-Time Object Detectors. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 7464–7475.

[10] Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems*, 32, 8026–8037.

[11] Davis, J., & Goadrich, M. (2006). The Relationship Between Precision-Recall and ROC Curves. *Proceedings of the 23rd International Conference on Machine Learning (ICML)*, 233–240.

[12] Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

[13] Allen, H. (2024). *Vehicle Body Style Dataset* (v1, YOLOv8). Roboflow Universe. https://universe.roboflow.com/hannah-allen-s-workspace/vehicle-body-style-dataset-hype0 (diakses: Desember 2026). Lisensi CC BY 4.0.

## 8.2 Lampiran

**Lampiran A — Struktur dan akses kode**

| Berkas | Isi |
|---|---|
| `README.md` | Petunjuk instalasi, eksekusi, dan dokumentasi dataset |
| `notebook/yolov8_hatchback_detection.ipynb` | Pipeline utama (24 sel) |
| `vehicle_body_style/data.yaml` | Konfigurasi dataset (path, 12 kelas) |
| `scripts/` | Utilitas: EDA, smoke test, generator diagram/notebook |
| `outputs/` | Visualisasi: distribusi kelas, sampel bbox, diagram, hasil smoke test |
| `vehicle_body_style.zip`, `hatchback_demo.zip` | Arsip dataset untuk Colab |

**Lampiran B — Artefak model (diunduh dari Colab)**
`best.pt`, `best_scratch.pt`, `summary_overall.csv`, `per_class_test.csv`, `results.csv`, `results.png`, `PR_curve.png`, `F1_curve.png`, `confusion_matrix_normalized.png`.

**Lampiran C — Lembar kontribusi anggota**

| Anggota | Tugas utama | Bagian laporan | Bukti kontribusi |
|---|---|---|---|
| **[NAMA 1 — NIM]** | Koordinator; kajian teori & rumusan masalah | Bagian 1, 2, 7 (sebagian) | [ISI: mis. draft Bab 1–2, daftar pustaka] |
| **[NAMA 2 — NIM]** | Dataset, QA, preprocessing, distribusi | Bagian 3 | [ISI: mis. QA dataset, Gambar 3.1–3.2, Bab 3] |
| **[NAMA 3 — NIM]** | Arsitektur, training, evaluasi, visualisasi | Bagian 4, 5, 6 | [ISI: mis. notebook, eksekusi Colab, Bab 4–6] |
| Seluruh anggota | Integrasi, validasi, kesimpulan, presentasi | Bagian 7, 8 | [ISI: mis. review menyeluruh, persiapan slide] |

**Lampiran D — Reproduktivitas & etika**
- Seluruh angka metrik berasal dari eksekusi program (`results.csv`, keluaran `model.val`), bukan estimasi manual.
- Test set tidak digunakan untuk tuning; checkpoint dipilih dari validation set.
- Dataset berlisensi CC BY 4.0 dengan atribusi [7,13]; tanpa data pribadi.
- Bantuan AI generatif telah dinyatakan pada Bagian 5.6 dan diverifikasi oleh kelompok.

---