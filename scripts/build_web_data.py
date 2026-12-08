import os, csv, json, random, shutil, glob

ROOT = r'D:\Semester 7\Kecerdasan Buatan\hacthback'
ART = os.path.join(ROOT, 'outputs', 'artifacts')
WEB_IMG = os.path.join(ROOT, 'assets', 'img')
WEB_DATA = os.path.join(ROOT, 'data')

os.makedirs(WEB_IMG, exist_ok=True)
os.makedirs(WEB_DATA, exist_ok=True)

# ---------- JSON dari CSV ----------
with open(os.path.join(ART, 'summary_overall.csv')) as f:
    rows = list(csv.DictReader(f))

def fnum(v):
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return v

metrics = {}
for r in rows:
    key = 'main' if 'pretrained' in r['model'] else 'baseline'
    metrics[key] = {
        'label': r['model'],
        'precision': fnum(r['Precision']),
        'recall': fnum(r['Recall']),
        'map50': fnum(r['mAP@0.5']),
        'map5095': fnum(r['mAP@0.5:0.95']),
    }
metrics['info'] = {
    'epochs': 50, 'imgsz': 640, 'batch': 16, 'optimizer': 'SGD',
    'test_images': 987, 'train_images': 7014, 'valid_images': 1999,
}
with open(os.path.join(WEB_DATA, 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

with open(os.path.join(ART, 'per_class_test.csv')) as f:
    rows = list(csv.DictReader(f))
per = []
for r in rows:
    name = r.get('') or list(r.values())[0]
    if not name:
        continue
    per.append({
        'class': name,
        'precision': fnum(r['Precision']),
        'recall': fnum(r['Recall']),
        'map50': fnum(r['mAP@0.5']),
        'map5095': fnum(r['mAP@0.5:0.95']),
        'focus': name == 'Hatchback',
    })
with open(os.path.join(WEB_DATA, 'per_class.json'), 'w') as f:
    json.dump(per, f, indent=2)

with open(os.path.join(ART, 'results.csv')) as f:
    rows = list(csv.DictReader(f))
epochs = []
for r in rows:
    epochs.append({
        'epoch': int(r['epoch']),
        'train_box': round(float(r['train/box_loss']), 4),
        'train_cls': round(float(r['train/cls_loss']), 4),
        'train_dfl': round(float(r['train/dfl_loss']), 4),
        'precision': round(float(r['metrics/precision(B)']), 4),
        'recall': round(float(r['metrics/recall(B)']), 4),
        'map50': round(float(r['metrics/mAP50(B)']), 4),
        'map5095': round(float(r['metrics/mAP50-95(B)']), 4),
        'val_box': round(float(r['val/box_loss']), 4),
        'val_cls': round(float(r['val/cls_loss']), 4),
        'val_dfl': round(float(r['val/dfl_loss']), 4),
        'lr0': round(float(r['lr/pg0']), 8),
    })
with open(os.path.join(WEB_DATA, 'epochs.json'), 'w') as f:
    json.dump(epochs, f, indent=2)

classes = ['Convertible', 'Crossover', 'Fastback', 'Hardtop Convertible', 'Hatchback',
           'MPV', 'Minibus', 'Pickup Truck', 'SUV', 'Sedan', 'Sports', 'Wagon']
with open(os.path.join(WEB_DATA, 'classes.json'), 'w') as f:
    json.dump({'classes': classes, 'focus': 'Hatchback', 'focus_index': 4}, f, indent=2)

print('JSON ok:', os.listdir(WEB_DATA))

# ---------- Salin gambar ----------
copies = {
    os.path.join(ART, 'results.png'): 'results.png',
    os.path.join(ART, 'confusion_matrix.png'): 'confusion_matrix.png',
    os.path.join(ART, 'confusion_matrix_normalized.png'): 'confusion_matrix_normalized.png',
    os.path.join(ART, 'BoxPR_curve.png'): 'curve_pr.png',
    os.path.join(ART, 'BoxF1_curve.png'): 'curve_f1.png',
    os.path.join(ART, 'BoxP_curve.png'): 'curve_p.png',
    os.path.join(ART, 'BoxR_curve.png'): 'curve_r.png',
    os.path.join(ROOT, 'outputs', 'distribusi_kelas.png'): 'distribusi_kelas.png',
    os.path.join(ROOT, 'outputs', 'samples_bbox.png'): 'samples_bbox.png',
    os.path.join(ROOT, 'outputs', 'diagram_alur_sistem.png'): 'diagram_alur_sistem.png',
    os.path.join(ROOT, 'outputs', 'diagram_arsitektur_yolov8.png'): 'diagram_arsitektur_yolov8.png',
}
for src, dst in copies.items():
    if os.path.exists(src):
        shutil.copy(src, os.path.join(WEB_IMG, dst))
    else:
        print('MISSING:', src)
print('gambar ok:', len(os.listdir(WEB_IMG)), 'file')

# ---------- Contoh prediksi pada citra test ----------
from ultralytics import YOLO
from PIL import Image

model = YOLO(os.path.join(ART, 'best.pt'))
test_dir = os.path.join(ROOT, 'vehicle_body_style', 'test', 'images')
files = sorted(os.listdir(test_dir))
random.seed(11)
picks = random.sample(files, 6)
for i, f in enumerate(picks, 1):
    r = model.predict(os.path.join(test_dir, f), imgsz=640, conf=0.3, verbose=False)[0]
    im = Image.fromarray(r.plot()[:, :, ::-1])
    im.thumbnail((760, 760))
    im.save(os.path.join(WEB_IMG, f'pred_test_{i}.jpg'), quality=88)
print('prediksi contoh ok:', [f for f in os.listdir(WEB_IMG) if f.startswith('pred_')])
print('DONE')
