import os, shutil, sys
import numpy as np

ART = r'D:\Semester 7\Kecerdasan Buatan\hacthback\outputs\artifacts'
ROOT = r'D:\Semester 7\Kecerdasan Buatan\hacthback'

from ultralytics import YOLO
import onnxruntime as ort

print('numpy', np.__version__, '| onnxruntime', ort.__version__)

best = os.path.join(ART, 'best.pt')
model = YOLO(best)

os.makedirs(os.path.join(ROOT, 'model'), exist_ok=True)
out_dir = model.export(format='onnx', imgsz=640)
print('EXPORTED:', out_dir, round(os.path.getsize(out_dir) / 1024 / 1024, 2), 'MB')

import onnx
m = onnx.load(out_dir)
onnx.checker.check_model(m)
inp = m.graph.input[0]
out = m.graph.output[0]
shape_in = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
shape_out = [d.dim_param or d.dim_value for d in out.type.tensor_type.shape.dim]
print('input shape :', shape_in)
print('output shape:', shape_out)

dest = os.path.join(ROOT, 'model', 'yolov8n.onnx')
shutil.copy(out_dir, dest)
shutil.copy(best, os.path.join(ROOT, 'model', 'best.pt'))
shutil.copy(os.path.join(ART, 'best_scratch.pt'), os.path.join(ROOT, 'model', 'best_scratch.pt'))
print('copied to model/')
print('OK')
