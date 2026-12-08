import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

names = ['Convertible', 'Crossover', 'Fastback', 'Hardtop Conv.', 'Hatchback', 'MPV',
         'Minibus', 'Pickup Truck', 'SUV', 'Sedan', 'Sports', 'Wagon']
train = [584, 576, 589, 577, 590, 589, 580, 587, 580, 595, 583, 584]
valid = [164, 167, 159, 167, 166, 167, 168, 163, 168, 164, 168, 178]
test = [81, 81, 82, 84, 81, 88, 84, 84, 81, 76, 83, 82]

x = np.arange(len(names))
w = 0.27
fig, ax = plt.subplots(figsize=(11, 4.8))
b1 = ax.bar(x - w, train, w, label='train (7014)', color='#3b82f6')
b2 = ax.bar(x, valid, w, label='valid (1999)', color='#22c55e')
b3 = ax.bar(x + w, test, w, label='test (987)', color='#ef4444')
ax.bar_label(b1, fontsize=6.5, padding=1)
ax.bar_label(b2, fontsize=6.5, padding=1)
ax.bar_label(b3, fontsize=6.5, padding=1)
ax.set_xticks(x, names, rotation=30, ha='right')
ax.set_ylabel('jumlah box')
ax.set_title('Distribusi anotasi per kelas dan split (12 kelas, seimbang)')
ax.legend()
ax.set_ylim(0, 700)
plt.tight_layout()
plt.savefig(r'D:\Semester 7\Kecerdasan Buatan\hacthback\outputs\distribusi_kelas.png',
            dpi=150, facecolor='white')
print('saved distribusi_kelas.png')
