import os, glob, random
from PIL import Image

ROOT = r'D:\Semester 7\Kecerdasan Buatan\hacthback'
test_dir = os.path.join(ROOT, 'vehicle_body_style', 'test', 'images')
out_dir = os.path.join(ROOT, 'assets', 'img')
files = sorted(glob.glob(os.path.join(test_dir, '*.jpg')) + glob.glob(os.path.join(test_dir, '*.png')))
random.seed(7)
picks = random.sample(files, 3)
for i, f in enumerate(picks, 1):
    im = Image.open(f).convert('RGB')
    im.thumbnail((1024, 1024))
    im.save(os.path.join(out_dir, f'sample_{i}.jpg'), quality=82)
    print(f'sample_{i}.jpg', im.size, os.path.getsize(os.path.join(out_dir, f'sample_{i}.jpg')) // 1024, 'KB')
print('OK')
