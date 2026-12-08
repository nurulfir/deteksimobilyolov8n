import os, random, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = r'D:\Semester 7\Kecerdasan Buatan\hacthback\vehicle_body_style'
OUT = r'D:\Semester 7\Kecerdasan Buatan\hacthback\outputs\samples_bbox.png'
names = ['Convertible', 'Crossover', 'Fastback', 'Hardtop Convertible', 'Hatchback', 'MPV',
         'Minibus', 'Pickup Truck', 'SUV', 'Sedan', 'Sports', 'Wagon']

random.seed(42)
lbl_dir = os.path.join(ROOT, 'train', 'labels')
img_dir = os.path.join(ROOT, 'train', 'images')
img_map = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}

hb, other = [], []
for f in os.listdir(lbl_dir):
    cls = int(open(os.path.join(lbl_dir, f)).readline().split()[0])
    (hb if cls == 4 else other).append(f)

picks = random.sample(hb, 4) + random.sample(other, 8)
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
for ax, f in zip(axes.flat, picks):
    stem = os.path.splitext(f)[0]
    im = Image.open(os.path.join(img_dir, img_map[stem]))
    w, h = im.size
    ax.imshow(im)
    for line in open(os.path.join(lbl_dir, f)):
        if not line.strip():
            continue
        c, cx, cy, bw, bh = map(float, line.split())
        ax.add_patch(Rectangle((cx * w - bw * w / 2, cy * h - bh * h / 2),
                               bw * w, bh * h, fill=False, edgecolor='lime', lw=2))
        ax.set_title(names[int(c)], fontsize=10)
    ax.axis('off')
plt.suptitle('Sampel bbox train (hijau = GT)', fontsize=14)
plt.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
plt.savefig(OUT, dpi=110)
print('saved', OUT)
