"""Verifikasi paritas: algoritma letterbox+decode+NMS identik JS vs prediksi Ultralytics (best.pt)."""
import os, glob, math, json
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO
from PIL import Image

ROOT = r'D:\Semester 7\Kecerdasan Buatan\hacthback'
ONNX = os.path.join(ROOT, 'model', 'yolov8n.onnx')
INPUT, PAD, IOU_NMS, CONF = 640, 114, 0.45, 0.25
CLASSES = ['Convertible', 'Crossover', 'Fastback', 'Hardtop Convertible', 'Hatchback',
           'MPV', 'Minibus', 'Pickup Truck', 'SUV', 'Sedan', 'Sports', 'Wagon']


def letterbox(img):
    w, h = img.size
    scale = min(INPUT / w, INPUT / h)
    nw, nh = round(w * scale), round(h * scale)
    pad_x = (INPUT - nw) // 2
    pad_y = (INPUT - nh) // 2
    canvas = Image.new('RGB', (INPUT, INPUT), (PAD, PAD, PAD))
    canvas.paste(img.resize((nw, nh)), (pad_x, pad_y))
    a = np.asarray(canvas, dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None], scale, pad_x, pad_y, w, h


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / uni if uni > 0 else 0.0


def decode_js(out, scale, pad_x, pad_y, w, h, conf_thr):
    nc = len(CLASSES)
    stride = out.shape[1]
    boxes = []
    for i in range(stride):
        scores = out[4:nc + 4, i]
        c = int(scores.argmax())
        if scores[c] < conf_thr:
            continue
        cx = out[0, i] / scale - pad_x / scale
        cy = out[1, i] / scale - pad_y / scale
        bw, bh = out[2, i] / scale, out[3, i] / scale
        boxes.append([max(0, cx - bw / 2), max(0, cy - bh / 2),
                      min(w, cx + bw / 2), min(h, cy + bh / 2),
                      float(scores[c]), c])
    boxes.sort(key=lambda b: -b[4])
    keep, dead = [], set()
    for i, b in enumerate(boxes):
        if i in dead or len(keep) >= 100:
            continue
        keep.append(b)
        for j in range(i + 1, len(boxes)):
            if j in dead or boxes[j][5] != b[5]:
                continue
            if iou(b, boxes[j]) > IOU_NMS:
                dead.add(j)
    return keep


def iou_pairs(a, b):
    best = 0.0
    for x in a:
        for y in b:
            if x[5] == y[5]:
                best = max(best, iou(x[:4], y[:4]))
    return best


sess = ort.InferenceSession(ONNX)
model = YOLO(os.path.join(ROOT, 'outputs', 'artifacts', 'best.pt'))
files = sorted(glob.glob(os.path.join(ROOT, 'vehicle_body_style', 'test', 'images', '*.jpg')))[:8]

results = []
for f in files:
    img = Image.open(f).convert('RGB')
    lb, scale, pad_x, pad_y, w, h = letterbox(img)
    out = sess.run(None, {'images': lb})[0][0, :, :]
    mine = decode_js(out, scale, pad_x, pad_y, w, h, CONF)

    r = model.predict(f, imgsz=640, conf=CONF, verbose=False)[0]
    ref = [[float(b[0]), float(b[1]), float(b[2]), float(b[3]),
            float(r.boxes.conf[k]), int(r.boxes.cls[k])] for k, b in enumerate(r.boxes.xyxy.tolist())]

    ioum = iou_pairs(mine, ref)
    classes_mine = sorted(set(int(b[5]) for b in mine))
    classes_ref = sorted(set(int(b[5]) for b in ref))
    ok = classes_mine == classes_ref and ioum > 0.85
    results.append(ok)
    print(f"{os.path.basename(f):>38} | mine {len(mine):2d} ref {len(ref):2d} | class {'OK' if classes_mine == classes_ref else 'DIFF'} "
          f"| bestIoU {ioum:.3f} | {'PASS' if ok else 'FAIL'}")
    if not ok:
        print('   mine:', [(CLASSES[b[5]], round(b[4], 3)) for b in mine[:5]])
        print('   ref :', [(CLASSES[b[5]], round(b[4], 3)) for b in ref[:5]])

print('---')
print(f'PASS {sum(results)}/{len(results)}')
