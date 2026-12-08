import os
root = r'D:\Semester 7\Kecerdasan Buatan\hacthback\vehicle_body_style'
tot = 0
for s in ['train', 'valid', 'test']:
    for sub in ['images', 'labels']:
        p = os.path.join(root, s, sub)
        sz = sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p))
        tot += sz
        print(s, sub, round(sz / 1024 / 1024, 1), 'MB')
print('TOTAL', round(tot / 1024 / 1024, 1), 'MB')
