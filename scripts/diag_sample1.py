"""Diagnosa selisih: decode identik-JS pada sample_1 vs Ultralytics."""
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO
from PIL import Image

IMG = r'D:\Semester 7\Kecerdasan Buatan\hacthback\assets\img\sample_1.jpg'
ONNX = r'D:\Semester 7\Kecerdasan Buatan\hacthback\model\yolov8n.onnx'
CLASSES = ['Convertible', 'Crossover', 'Fastback', 'Hardtop Convertible', 'Hatchback',
           'MPV', 'Minibus', 'Pickup Truck', 'SUV', 'Sedan', 'Sports', 'Wagon']
INPUT, PAD, IOU_NMS = 640, 114, 0.45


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
    stride = out.shape[1]
    boxes = []
    for i in range(stride):
        scores = out[4:16, i]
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


img = Image.open(IMG).convert('RGB')
print('size', img.size)
lb, scale, px, py, w, h = letterbox(img)
sess = ort.InferenceSession(ONNX)
out = sess.run(None, {'images': lb})[0][0]

stride = out.shape[1]
cands = []
for i in range(stride):
    scores = out[4:16, i]
    c = int(scores.argmax())
    if scores[c] >= 0.30:
        cx, cy, bw, bh = out[0, i], out[1, i], out[2, i], out[3, i]
        cands.append((round(float(scores[c]), 3), CLASSES[c], i, c,
                      round(cx - bw / 2, 1), round(cy - bh / 2, 1),
                      round(cx + bw / 2, 1), round(cy + bh / 2, 1)))
cands.sort(reverse=True)
print(f'RAW kandidat >=0.30: {len(cands)}')
for c in cands[:15]:
    print('  ', c)

kept = decode_js(out, scale, px, py, w, h, 0.30)
print(f'POST-NMS: {len(kept)}')
for b in kept:
    print('  ', CLASSES[b[5]], round(b[4], 3), [round(x, 1) for x in b[:4]])

m = YOLO(r'D:\Semester 7\Kecerdasan Buatan\hacthback\outputs\artifacts\best.pt')
r = m.predict(IMG, imgsz=640, conf=0.3, verbose=False)[0]
print('ULTRALYTICS:', len(r.boxes))
for c, cf, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy.tolist()):
    print('  ', CLASSES[int(c)], round(float(cf), 3), [round(x, 1) for x in b])
