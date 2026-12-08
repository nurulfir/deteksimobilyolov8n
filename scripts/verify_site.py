"""Verifikasi lokal: serve root via HTTPThread, cek status semua halaman/aset, parse HTML & JSON."""
import os, json, threading, urllib.request, urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from html.parser import HTMLParser

ROOT = r'D:\Semester 7\Kecerdasan Buatan\hacthback'
os.chdir(ROOT)

class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a): pass

srv = ThreadingHTTPServer(('127.0.0.1', 8765), Quiet)
t = threading.Thread(target=srv.serve_forever, daemon=True)
t.start()

class Check(HTMLParser):
    VOID = {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}
    def __init__(self):
        super().__init__(); self.stack=[]; self.err=[]
        self.ids=set(); self.dup=[]
    def handle_starttag(self, tag, attrs):
        d=dict(attrs)
        if 'id' in d:
            if d['id'] in self.ids: self.dup.append(d['id'])
            self.ids.add(d['id'])
        if tag not in self.VOID: self.stack.append(tag)
    def handle_endtag(self, tag):
        if tag in self.VOID: return
        if not self.stack: self.err.append('extra </%s>' % tag); return
        if self.stack[-1]==tag: self.stack.pop()
        else: self.err.append('mismatch </%s> (open: %s)' % (tag, self.stack[-3:]))

pages = ['index.html','evaluation.html','training.html','dataset.html','demo.html']
assets = [
    'assets/css/style.css','assets/js/charts.js','assets/js/inference.js',
    'data/metrics.json','data/per_class.json','data/epochs.json','data/classes.json',
    'model/yolov8n.onnx',
    'assets/img/results.png','assets/img/confusion_matrix.png','assets/img/confusion_matrix_normalized.png',
    'assets/img/curve_pr.png','assets/img/curve_f1.png','assets/img/curve_p.png','assets/img/curve_r.png',
    'assets/img/distribusi_kelas.png','assets/img/samples_bbox.png',
    'assets/img/diagram_alur_sistem.png','assets/img/diagram_arsitektur_yolov8.png',
    'assets/img/pred_test_1.jpg','assets/img/pred_test_2.jpg','assets/img/pred_test_3.jpg',
    'assets/img/pred_test_4.jpg','assets/img/pred_test_5.jpg','assets/img/pred_test_6.jpg',
    'assets/img/sample_1.jpg','assets/img/sample_2.jpg','assets/img/sample_3.jpg',
]

fail = 0
for u in pages + assets:
    try:
        with urllib.request.urlopen('http://127.0.0.1:8765/' + urllib.parse.quote(u), timeout=10) as r:
            data = r.read()
            size = len(data)
            ok = r.status == 200 and size > 0
    except Exception as e:
        ok, size, data = False, 0, b''
        print('  ERR', u, e)
    if not ok: fail += 1
    if ok and u.endswith('.html'):
        c = Check(); c.feed(data.decode('utf-8'))
        if c.err or c.stack or c.dup:
            fail += 1
            print('  HTML-ISSUE', u, 'errs=', c.err[:3], 'unclosed=', c.stack, 'dupids=', c.dup)
    if ok and u.endswith('.json'):
        try: json.loads(data)
        except Exception as e:
            fail += 1; print('  JSON-FAIL', u, e)
    print(f'{"OK " if ok else "FAIL"} {size:>9,}  {u}')

srv.shutdown()
print('---')
print('SEMUA LULUS' if fail == 0 else f'{fail} MASALAH')
