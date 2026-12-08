import os, sys, time
from ultralytics import YOLO

DATA = r'D:\Semester 7\Kecerdasan Buatan\hacthback\vehicle_body_style\data.yaml'
OUT = r'D:\Semester 7\Kecerdasan Buatan\hacthback\outputs\smoke'
t0 = time.time()

model = YOLO('yolov8n.pt')
model.train(
    data=DATA, epochs=1, imgsz=320, batch=4, fraction=0.02, seed=0,
    optimizer='SGD', lr0=0.01, lrf=0.01, momentum=0.937,
    weight_decay=0.0005, warmup_epochs=1,
    project=OUT, name='main', exist_ok=True, verbose=True, device='cpu',
)
best = os.path.join(OUT, 'main', 'weights', 'best.pt')
print('BEST:', best, os.path.exists(best))

m = YOLO(best).val(
    split='test', imgsz=320, batch=4, fraction=0.05, conf=0.001, iou=0.6,
    plots=True, project=OUT, name='eval', exist_ok=True, device='cpu',
)
print('mAP50:', round(float(m.box.map50), 4), 'mAP:', round(float(m.box.map), 4),
      'P:', round(float(m.box.mp), 4), 'R:', round(float(m.box.mr), 4))
name_list = list(m.names.values()) if isinstance(m.names, dict) else list(m.names)
print('Hatchback:', name_list.index('Hatchback'), 'p=', round(float(m.box.p[4]), 3))

pred_dir = os.path.join(OUT, 'pred')
os.makedirs(pred_dir, exist_ok=True)
import glob
img = glob.glob(os.path.join(os.path.dirname(DATA), 'test', 'images', '*'))[0]
r = YOLO(best).predict(img, imgsz=320, verbose=False)[0]
print('predict boxes:', len(r.boxes), 'on', os.path.basename(img))
print('SMOKE OK', round(time.time() - t0, 1), 's')
