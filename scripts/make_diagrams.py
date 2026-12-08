import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

OUT = r'D:\Semester 7\Kecerdasan Buatan\hacthback\outputs'
os.makedirs(OUT, exist_ok=True)


def box(ax, x, y, w, h, text, fc='#dbeafe', ec='#1e40af', fs=9, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.03',
                                facecolor=fc, edgecolor=ec, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)


def arrow(ax, p1, p2, color='#334155'):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=16,
                                 color=color, linewidth=1.6, shrinkA=1, shrinkB=1))


# ---------- Diagram 1: Alur sistem ----------
fig, ax = plt.subplots(figsize=(8.6, 11.8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis('off')
ax.text(5, 13.7, 'Diagram Alur Sistem — Deteksi Kendaraan (Fokus Hatchback)',
        ha='center', fontsize=13, fontweight='bold')

box(ax, 1.5, 12.5, 7.0, 0.95,
    'Dataset: Vehicle Body Style (Roboflow/CompCars)\n10.000 citra • 12 kelas • lisensi CC BY 4.0',
    fc='#fef9c3', ec='#a16207')
arrow(ax, (5, 12.5), (5, 11.85))

box(ax, 0.7, 10.9, 8.6, 0.95,
    'Pra-pemrosesan & QA: validasi pasangan image–label (0 mismatch)\nresize 640×640 • hitung distribusi box per kelas',
    fc='#dbeafe', ec='#1e40af', fs=8.5)

# split boxes
box(ax, 0.7, 9.15, 2.7, 1.1, 'TRAIN\n7.014 citra', fc='#dcfce7', ec='#15803d')
box(ax, 3.65, 9.15, 2.7, 1.1, 'VALID\n1.999 citra', fc='#dcfce7', ec='#15803d')
box(ax, 6.6, 9.15, 2.7, 1.1, 'TEST\n987 citra (10%)', fc='#fee2e2', ec='#b91c1c')

arrow(ax, (2.05, 10.9), (2.05, 10.25))
arrow(ax, (5.0, 10.9), (5.0, 10.25))
arrow(ax, (7.95, 10.9), (7.95, 10.25))
ax.text(2.05, 10.55, '70%', ha='center', fontsize=8, color='#15803d')
ax.text(5, 10.55, '20%', ha='center', fontsize=8, color='#15803d')
ax.text(7.95, 10.55, '10%', ha='center', fontsize=8, color='#b91c1c')
ax.text(5, 8.85, 'split bawaan per citra sumber (anti-leakage) • test hanya untuk evaluasi akhir',
        ha='center', fontsize=7.5, color='#b91c1c', style='italic')

# train down to models (valid dipakai untuk monitoring saat training)
arrow(ax, (2.05, 9.15), (2.05, 8.55))
ax.text(3.55, 8.85, 'validasi dipakai\nsaat training', ha='center', fontsize=7,
        style='italic', color='#0369a1')

box(ax, 0.5, 7.35, 3.1, 1.2,
    'MODEL UTAMA\nYOLOv8n (pretrained COCO)\n50 epoch • SGD • imgsz 640',
    fc='#ede9fe', ec='#6d28d9')
box(ax, 6.4, 7.35, 3.1, 1.2,
    'BASELINE\nYOLOv8n dari nol\n(pretrained=False, config sama)',
    fc='#fce7f3', ec='#be185d')
arrow(ax, (3.6, 7.95), (6.4, 7.95), color='#6d28d9')
ax.text(5, 8.18, 'pembanding', ha='center', fontsize=8, style='italic', color='#6d28d9')
arrow(ax, (2.05, 7.35), (2.05, 6.8))
arrow(ax, (7.95, 7.35), (7.95, 6.8))

box(ax, 0.5, 5.7, 3.1, 1.1,
    'Validasi tiap epoch\ncheckpoint = val mAP terbaik\n(early stopping patience)',
    fc='#e0f2fe', ec='#0369a1')
box(ax, 6.4, 5.7, 3.1, 1.1,
    'Validasi tiap epoch\ncheckpoint = val mAP terbaik',
    fc='#e0f2fe', ec='#0369a1')

# both branches converge into evaluation
arrow(ax, (2.05, 5.7), (2.05, 5.15))
arrow(ax, (7.95, 5.7), (7.95, 5.15))
arrow(ax, (2.05, 5.15), (7.95, 5.15))
arrow(ax, (5.0, 5.15), (5.0, 4.6))

box(ax, 1.0, 3.5, 8.0, 1.1,
    'EVALUASI TEST SET (987 citra — tidak dipakai saat training/pemilihan hyperparameter)\n'
    'Precision • Recall • mAP@0.5 • mAP@0.5:0.95  (overall + per kelas, fokus Hatchback)',
    fc='#fee2e2', ec='#b91c1c', lw=1.8)
arrow(ax, (5, 3.5), (5, 3.05))
arrow(ax, (5, 3.05), (2.8, 3.05))
arrow(ax, (5, 3.05), (7.2, 3.05))
arrow(ax, (2.8, 3.05), (2.8, 2.55))
arrow(ax, (7.2, 3.05), (7.2, 2.55))

box(ax, 1.0, 1.5, 3.6, 1.05,
    'Analisis & visualisasi\nkurva PR/F1 • confusion matrix\ncontoh prediksi (test & galeri)',
    fc='#dbeafe', ec='#1e40af')
box(ax, 5.4, 1.5, 3.6, 1.05,
    'Artefak & laporan\nbest.pt • results.csv • README\nlaporan PDF + presentasi',
    fc='#dbeafe', ec='#1e40af')
arrow(ax, (4.6, 2.0), (5.4, 2.0))

ax.text(5, 1.05, 'Aliran: kuning = sumber data, biru = pra-pemrosesan/analisis, hijau = data latih/valid,\n'
        'merah = data uji terisolasi, ungu = pelatihan model utama, pink = baseline, biru muda = validasi.',
        ha='center', fontsize=7.5, style='italic', color='#475569')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'diagram_alur_sistem.png'), dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print('saved diagram_alur_sistem.png')

# ---------- Diagram 2: Arsitektur YOLOv8 ----------
fig, ax = plt.subplots(figsize=(11.5, 7.2))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis('off')
ax.text(8, 9.7, 'Arsitektur YOLOv8n — CNN-based One-Stage Object Detector',
        ha='center', fontsize=13, fontweight='bold')

box(ax, 0.3, 4.2, 1.7, 1.6, 'Input\n640×640×3', fc='#f1f5f9', ec='#475569', fs=9)

box(ax, 2.4, 2.6, 4.2, 4.8,
    'BACKBONE\n(CSPDarknet)\n\nConv 3×3 (stem)\n'
    'C2f ×4  →  P3  (80×80×128)\nC2f ×6  →  P4  (40×40×256)\n'
    'C2f ×6  →  P5  (20×20×512)\nSPPF\n\nAktivasi: SiLU',
    fc='#dbeafe', ec='#1e40af', fs=8.5)
arrow(ax, (2.0, 5.0), (2.4, 5.0))

box(ax, 7.0, 2.6, 3.6, 4.8,
    'NECK\n(PAN-FPN)\n\nTop-down:\njalan FPN\n\nBottom-up:\njalan PAN\n\nFusi multi-scale\nP3, P4, P5\n\nAktivasi: SiLU',
    fc='#dcfce7', ec='#15803d', fs=8.5)
arrow(ax, (6.6, 6.2), (7.0, 5.7))
arrow(ax, (6.6, 5.0), (7.0, 5.0))
arrow(ax, (6.6, 3.8), (7.0, 4.3))

box(ax, 11.0, 2.6, 2.6, 4.8,
    'HEAD\n(Decoupled)\n\n3 skala:\n80×80, 40×40, 20×20\n\nBranch cls (BCE)\nBranch reg (CIoU+DFL)\n\nTanpa akt. akhir\n(logit mentah)',
    fc='#fce7f3', ec='#be185d', fs=8.5)
arrow(ax, (10.6, 5.7), (11.0, 5.7))
arrow(ax, (10.6, 5.0), (11.0, 5.0))
arrow(ax, (10.6, 4.3), (11.0, 4.3))

box(ax, 14.0, 4.0, 1.8, 2.0,
    'Output\n\nbbox (x,y,w,h)\nscore per kelas\n→ NMS',
    fc='#fef9c3', ec='#a16207', fs=8.5)
arrow(ax, (13.6, 5.0), (14.0, 5.0))

box(ax, 7.0, 0.7, 6.6, 1.1,
    'Loss = BCEClassification + CIoUBox + DFL (Distribution Focal Loss)\n'
    'Optimizer SGD: lr0=0.01, momentum=0.937, weight_decay=5e-4, warmup 3 epoch',
    fc='#f8fafc', ec='#94a3b8', fs=8.5)
ax.text(8, 0.35, 'YOLOv8 (Jocher et al., 2023) — model n ≈ 3,2 juta parameter; deteksi satu tahap: regresi bbox + klasifikasi serentak.',
        ha='center', fontsize=8, style='italic', color='#475569')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'diagram_arsitektur_yolov8.png'), dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print('saved diagram_arsitektur_yolov8.png')
