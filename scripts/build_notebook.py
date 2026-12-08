import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# Deteksi Objek Kendaraan pada Citra — Fokus Hatchback
**TIF701 Kecerdasan Buatan — Topik 10: Object Detection with CNN-based Detector**

Notebook ini berisi pipeline lengkap:
1. Setup environment (Google Colab free GPU / lokal)
2. Exploratory Data Analysis (EDA) & visualisasi anotasi
3. Training **YOLOv8n** (CNN-based detector)
4. Baseline: model yang sama dilatih **dari nol** (tanpa bobot COCO) — mengukur manfaat transfer learning
5. Evaluasi pada **test set**: Precision, Recall, mAP@0.5, mAP@0.5:0.95 (overall + per kelas, fokus **Hatchback**)
6. Inferensi kualitatif & ekspor artefak (`best.pt`, kurva, confusion matrix)

> **Catatan integritas**: split train/val/test berasal dari ekspor Roboflow (dipisah berdasarkan citra sumber). **Test set tidak pernah dipakai untuk tuning hyperparameter** — hanya untuk evaluasi akhir.""")
code("""# 1. SETUP
import sys, subprocess
try:
    import ultralytics
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics'])
    import ultralytics  # import ulang setelah instalasi

import torch
from ultralytics import YOLO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, glob, random, zipfile

print('Python   :', sys.version.split()[0])
print('PyTorch  :', torch.__version__)
print('Ultralytics:', ultralytics.__version__)
cuda = torch.cuda.is_available()
print('CUDA     :', cuda, '-', torch.cuda.get_device_name(0) if cuda else 'CPU!')
if not cuda:
    print('PERINGATAN: GPU tidak aktif! Set Runtime > Change runtime type > T4 GPU, lalu jalankan ulang sel ini.')""")
md("""## 2. Dataset

Dataset: **Vehicle Body Style Dataset** (Roboflow, lisensi CC BY 4.0, basis CompCars — Yang et al., CVPR 2015).
Format YOLOv8, 12 kelas gaya bodi kendaraan, **Hatchback = indeks 4**.

| Split | Gambar | Box |
|---|---|---|
| train | 7014 | 7014 |
| valid | 1999 | 1999 |
| test | 987 | 987 |

**Cara pakai di Colab:**
1. Upload `vehicle_body_style.zip` (±556 MB) ke **Google Drive** (mis. folder `tif701/`)
2. Ubah `ZIP_PATH` di sel di bawah sesuai lokasi file di Drive
3. Jalankan sel — dataset akan di-unzip ke `/content/`""")
code("""# 2. AKSES DATASET (Colab: mount Drive + unzip)
# ==== SESUAIKAN PATH INI ====
ZIP_PATH = '/content/drive/MyDrive/tif701/vehicle_body_style.zip'
# ============================

if os.path.exists('/content'):
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except Exception as e:
        print('Bukan Colab / mount dilewati:', e)

if not os.path.exists(ZIP_PATH):
    cand = glob.glob('/content/drive/MyDrive/**/vehicle_body_style.zip', recursive=True)
    if cand:
        ZIP_PATH = cand[0]
        print('Ditemukan otomatis:', ZIP_PATH)
    else:
        raise FileNotFoundError('vehicle_body_style.zip tidak ditemukan — upload ke Drive dulu.')

os.makedirs('/content/data', exist_ok=True)
with zipfile.ZipFile(ZIP_PATH) as z:
    z.extractall('/content/data')

DATA = '/content/data/vehicle_body_style/data.yaml'
assert os.path.exists(DATA), DATA
print('data.yaml OK ->', DATA)
print(open(DATA).read())""")
md("""## 3. Exploratory Data Analysis""")
code("""# 3a. Distribusi kelas per split
import yaml
cfg = yaml.safe_load(open(DATA))
names = cfg['names']
root_dir = os.path.dirname(DATA)

def count_boxes(split):
    c = {}
    lbl_dir = os.path.join(root_dir, split, 'labels')
    for f in os.listdir(lbl_dir):
        for line in open(os.path.join(lbl_dir, f)):
            if line.strip():
                k = int(line.split()[0])
                c[k] = c.get(k, 0) + 1
    return c

splits = ['train', 'valid', 'test']
stats = {s: count_boxes(s) for s in splits}
df = pd.DataFrame({s: pd.Series(stats[s]) for s in splits}).fillna(0).astype(int)
df.index = [names[i] for i in df.index]
df['total'] = df.sum(axis=1)
print(df.sort_values('total', ascending=False))

ax = df[splits].plot(kind='bar', figsize=(12, 5), rot=35, title='Distribusi box per kelas dan split')
ax.axhline(0, color='k', lw=0.5)
plt.ylabel('jumlah box'); plt.tight_layout(); plt.show()""")
code("""# 3b. Visualisasi contoh anotasi (bbox GT)
lbl_dir = os.path.join(root_dir, 'train', 'labels')
img_dir = os.path.join(root_dir, 'train', 'images')
img_map = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}

hb, other = [], []
for f in os.listdir(lbl_dir):
    cls = int(open(os.path.join(lbl_dir, f)).readline().split()[0])
    (hb if cls == 4 else other).append(f)

random.seed(42)
picks = random.sample(hb, 4) + random.sample(other, 8)
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
for ax, f in zip(axes.flat, picks):
    stem = os.path.splitext(f)[0]
    from PIL import Image
    im = Image.open(os.path.join(img_dir, img_map[stem]))
    w, h = im.size
    ax.imshow(im)
    for line in open(os.path.join(lbl_dir, f)):
        if not line.strip():
            continue
        c, cx, cy, bw, bh = map(float, line.split())
        ax.add_patch(plt.Rectangle((cx * w - bw * w / 2, cy * h - bh * h / 2),
                                   bw * w, bh * h, fill=False, edgecolor='lime', lw=2))
        ax.set_title(names[int(c)], fontsize=10)
    ax.axis('off')
plt.suptitle('Contoh anotasi train (hijau = bounding box GT)', fontsize=14)
plt.tight_layout(); plt.show()""")
md("""## 4. Metode & Hyperparameter

| Komponen | Nilai | Keterangan |
|---|---|---|
| Arsitektur | **YOLOv8n** | CNN-based one-stage detector (CSPDarknet backbone + PAN-FPN + decoupled head) |
| Loss | CIoU + DFL + BCE | bawaan Ultralytics (bbox regression + classification) |
| Optimizer | SGD | lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=5e-4, warmup 3 epoch |
| Image size | 640×640 | sesuai resolusi dataset |
| Batch | 16 | |
| Epoch | 50 | bisa dinaikkan ke 100 bila waktu GPU cukup |
| Seed | 0 | agar hasil reproducible |
| Device | GPU Colab (T4) | |
| Augmentasi | default YOLOv8 | mosaic, flip, HSV, dll. |

**Baseline** = arsitektur & hyperparameter sama, tetapi **pretrained=False** (bobot dari nol, tanpa transfer learning dari COCO). Perbandingan mAP menunjukkan kontribusi transfer learning.""")
code("""# 4a. KONFIGURASI TRAINING
DATA = DATA  # dari sel sebelumnya
EPOCHS      = 50
IMGZ        = 640
BATCH       = 16
SEED        = 0
RUN_BASELINE = True   # set False bila waktu GPU terbatas

TRAIN_KW = dict(
    data=DATA, epochs=EPOCHS, imgsz=IMGZ, batch=BATCH, seed=SEED,
    optimizer='SGD', lr0=0.01, lrf=0.01, momentum=0.937,
    weight_decay=0.0005, warmup_epochs=3, patience=20,
    project='/content/runs', exist_ok=True, verbose=True,
)
print(TRAIN_KW)""")
md("""## 5. Training — Model Utama (YOLOv8n pretrained COCO)""")
code("""# 5. TRAINING MODEL UTAMA
model = YOLO('yolov8n.pt')   # pretrained COCO
results_main = model.train(name='yolov8n_main', **TRAIN_KW)
print('Best model:', '/content/runs/yolov8n_main/weights/best.pt')""")
md("""## 6. Baseline — YOLOv8n dari nol (tanpa pretrained)

Mengukur pengaruh **transfer learning**: arsitektur & hyperparameter identik, hanya inisialisasi bobot yang berbeda.""")
code("""# 6. TRAINING BASELINE (opsional)
if RUN_BASELINE:
    baseline = YOLO('yolov8n.yaml')   # arsitektur sama, bobot acak (tidak pakai COCO)
    results_base = baseline.train(name='yolov8n_scratch', **TRAIN_KW)
else:
    print('Baseline dilewati (RUN_BASELINE=False).')""")
md("""## 7. Evaluasi pada TEST SET

> Test set **hanya** dipakai di sini (evaluasi akhir), tidak untuk tuning.""")
code("""# 7a. Evaluasi model utama pada test split
best = YOLO('/content/runs/yolov8n_main/weights/best.pt')
m = best.val(split='test', imgsz=IMGZ, batch=BATCH, conf=0.001, iou=0.6,
             save_json=False, save_conf=True, plots=True,
             project='/content/runs', name='eval_main', exist_ok=True)

overall = {
    'model': 'yolov8n (pretrained)',
    'Precision': round(float(m.box.mp), 4),
    'Recall': round(float(m.box.mr), 4),
    'mAP@0.5': round(float(m.box.map50), 4),
    'mAP@0.5:0.95': round(float(m.box.map), 4),
}
print(overall)""")
code("""# 7b. Evaluasi baseline pada test split (jika dijalankan)
rows = [overall]
if RUN_BASELINE:
    bb = YOLO('/content/runs/yolov8n_scratch/weights/best.pt')
    mb = bb.val(split='test', imgsz=IMGZ, batch=BATCH, conf=0.001, iou=0.6,
                plots=True, project='/content/runs', name='eval_baseline', exist_ok=True)
    rows.append({
        'model': 'yolov8n (scratch)',
        'Precision': round(float(mb.box.mp), 4),
        'Recall': round(float(mb.box.mr), 4),
        'mAP@0.5': round(float(mb.box.map50), 4),
        'mAP@0.5:0.95': round(float(mb.box.map), 4),
    })

summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv('/content/runs/summary_overall.csv', index=False)""")
code("""# 7c. Metrik PER KELAS — fokus Hatchback (kelas indeks 4)
per = {}
name_list = list(names.values()) if isinstance(names, dict) else list(names)
for i, nm in enumerate(name_list):
    per[nm] = {
        'Precision': round(float(m.box.p[i]), 4),
        'Recall': round(float(m.box.r[i]), 4),
        'mAP@0.5': round(float(m.box.ap50[i]), 4),
        'mAP@0.5:0.95': round(float(m.box.ap[i]), 4),
    }
per_df = pd.DataFrame(per).T
per_df['fokus'] = ['<== HATCHBACK' if n == 'Hatchback' else '' for n in per_df.index]
print(per_df.to_string())
per_df.to_csv('/content/runs/per_class_test.csv')

print('\\nRingkasan kelas Hatchback:')
print(per_df.loc['Hatchback', ['Precision', 'Recall', 'mAP@0.5', 'mAP@0.5:0.95']])""")
code("""# 7d. Kurva & confusion matrix (disimpan oleh ultralytics)
from IPython.display import Image as IPImage, display
base_dir = '/content/runs/eval_main'
for f in ['confusion_matrix_normalized.png', 'PR_curve.png', 'F1_curve.png', 'results.png']:
    p = os.path.join(base_dir, f)
    if os.path.exists(p):
        display(IPImage(p, width=700))
    else:
        print('tidak ada:', p)""")
md("""## 8. Inferensi Kualitatif

Contoh prediksi pada test set (ada ground truth) + galeri foto hatchback dari folder lokal (tanpa GT, qualitative only).""")
code("""# 8a. Prediksi pada 8 gambar test acak
from PIL import Image
test_imgs = sorted(os.listdir(os.path.join(root_dir, 'test', 'images')))
random.seed(1)
picks = random.sample(test_imgs, 8)
res_dir = '/content/runs/pred_test'
os.makedirs(res_dir, exist_ok=True)

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for ax, f in zip(axes.flat, picks):
    p = os.path.join(root_dir, 'test', 'images', f)
    r = best.predict(p, imgsz=IMGZ, conf=0.25, verbose=False)[0]
    im = Image.fromarray(r.plot()[:, :, ::-1])
    ax.imshow(im)
    ax.axis('off')
plt.suptitle('Prediksi YOLOv8n pada test set (conf >= 0.25)', fontsize=14)
plt.tight_layout(); plt.show()""")
code("""# 8b. Galeri hatchback (folder Hatchback/ — tanpa GT, uji kualitatif)
# Upload hatchback_demo.zip ke Drive (folder yang sama), lalu:
HB_ZIP = ZIP_PATH.replace('vehicle_body_style.zip', 'hatchback_demo.zip')
hb_dir = '/content/hatchback_demo'
if os.path.exists(HB_ZIP):
    os.makedirs(hb_dir, exist_ok=True)
    with zipfile.ZipFile(HB_ZIP) as z:
        z.extractall(hb_dir)
    hb_imgs = [os.path.join(dp, f) for dp, _, fs in os.walk(hb_dir) for f in fs
               if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.seed(7)
    picks = random.sample(hb_imgs, min(8, len(hb_imgs)))

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax, p in zip(axes.flat, picks):
        r = best.predict(p, imgsz=IMGZ, conf=0.4, verbose=False)[0]
        ax.imshow(Image.fromarray(r.plot()[:, :, ::-1]))
        ax.axis('off')
    plt.suptitle('Inferensi pada galeri Hatchback (kualitatif)', fontsize=14)
    plt.tight_layout(); plt.show()
else:
    print('hatchback_demo.zip tidak ditemukan — sel ini dilewati (opsional).')""")
md("""## 9. Ekspor Artefak

Mengunduh `best.pt`, ringkasan metrik, dan kurva training untuk dilampirkan ke laporan.""")
code("""# 9. ZIP + DOWNLOAD ARTEFAK
import shutil
out = '/content/artifacts'
os.makedirs(out, exist_ok=True)
for src in [
    '/content/runs/yolov8n_main/weights/best.pt',
    '/content/runs/yolov8n_main/results.csv',
    '/content/runs/summary_overall.csv',
    '/content/runs/per_class_test.csv',
]:
    if os.path.exists(src):
        shutil.copy(src, out)
for d in ['eval_main', 'yolov8n_main']:
    src = f'/content/runs/{d}'
    if os.path.isdir(src):
        for f in os.listdir(src):
            if f.endswith(('.png', '.csv')) and 'batch' not in f and 'val' not in f:
                shutil.copy(os.path.join(src, f), out)
if RUN_BASELINE and os.path.exists('/content/runs/yolov8n_scratch/weights/best.pt'):
    shutil.copy('/content/runs/yolov8n_scratch/weights/best.pt',
                os.path.join(out, 'best_scratch.pt'))

shutil.make_archive('/content/artifacts', 'zip', out)
print('Isi artifacts:', sorted(os.listdir(out)))

try:
    from google.colab import files
    files.download('/content/artifacts.zip')
except Exception:
    print('Unduh manual dari /content/artifacts.zip')""")
md("""## 10. Template Ringkasan Hasil (isi otomatis dari sel di atas — salin ke laporan)

**Tabel 1 — Perbandingan model pada test set (987 gambar)**

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| YOLOv8n (pretrained COCO) | *(isi dari 7b)* | | | |
| YOLOv8n (scratch/baseline) | *(isi dari 7b)* | | | |

**Tabel 2 — Metrik per kelas (fokus Hatchback)** — isi dari sel 7c.

**Tabel 3 — Hyperparameter** — dari sel 4.

**Gambar untuk laporan:**
- Contoh anotasi (sel 3b)
- Distribusi kelas (sel 3a)
- Kurva training `results.png` (sel 7d)
- PR curve & F1 curve (sel 7d)
- Confusion matrix (sel 7d)
- Contoh prediksi test set (sel 8a) & galeri Hatchback (sel 8b)""")

nb['cells'] = cells
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'colab': {'provenance': [], 'gpuType': 'T4', 'machine_shape': 'hm'},
    'accelerator': 'GPU',
}
import os
os.makedirs(r'D:\Semester 7\Kecerdasan Buatan\hacthback\notebook', exist_ok=True)
out_path = r'D:\Semester 7\Kecerdasan Buatan\hacthback\notebook\yolov8_hatchback_detection.ipynb'
with open(out_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print('written', out_path, len(cells), 'cells')
