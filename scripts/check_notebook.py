import nbformat
nb = nbformat.read(r'D:\Semester 7\Kecerdasan Buatan\hacthback\notebook\yolov8_hatchback_detection.ipynb', as_version=4)
nbformat.validate(nb)
bad = 0
for i, c in enumerate(nb.cells):
    if c.cell_type != 'code':
        continue
    src = c.source
    if '!pip' in src or 'drive.mount' in src:
        print(i, 'SKIP (magic/mount)')
        continue
    try:
        compile(src, f'cell{i}', 'exec')
    except SyntaxError as e:
        bad += 1
        print(i, 'SYNTAX ERR:', e)
print('cells', len(nb.cells), 'bad', bad)
