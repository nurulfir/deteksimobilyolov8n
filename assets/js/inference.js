/* inference.js — inferensi YOLOv8n ONNX di browser via ONNX Runtime Web (WASM) */
(function () {
  "use strict";

  const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/";
  const MODEL_URL = "model/yolov8n.onnx";
  const CLASSES_URL = "data/classes.json";
  const INPUT = 640;
  const PAD = 114;
  const IOU_NMS = 0.45;
  const MAX_DET = 100;
  const COLORS = [
    "#2563eb", "#0d9488", "#7c3aed", "#db2777", "#d97706", "#059669",
    "#dc2626", "#0891b2", "#65a30d", "#4f46e5", "#e11d48", "#b45309",
  ];

  const $ = (id) => document.getElementById(id);
  const canvas = $("canvas");
  const ctx = canvas.getContext("2d");
  const statusEl = $("status");
  const listEl = $("detections");
  const fileInput = $("file-input");
  const dropZone = $("drop-zone");
  const confRange = $("conf-range");
  const confVal = $("conf-val");

  let session = null;
  let loading = null;
  let classes = ["class 0", "class 1"];
  let focusName = "Hatchback";
  let currentImage = null;
  let lastOutput = null;   // Float32Array 1×16×8400
  let lastLb = null;       // {scale, padX, padY, w, h}

  if (window.ort) {
    ort.env.wasm.wasmPaths = ORT_CDN;
    ort.env.wasm.numThreads = 1; // tanpa COOP/COEP di Pages → single thread
  }

  function setStatus(msg, kind) {
    statusEl.className = "status" + (kind ? " " + kind : "");
    statusEl.innerHTML = kind === "loading"
      ? '<span class="spinner"></span>' + msg
      : msg;
  }

  async function ensureModel() {
    if (session) return session;
    if (loading) return loading;
    loading = (async () => {
      if (!window.ort) throw new Error("ONNX Runtime Web gagal dimuat (cek koneksi CDN)");
      setStatus("Memuat model ONNX (12 MB)…", "loading");
      const [meta, s] = await Promise.all([
        fetch(CLASSES_URL).then((r) => r.json()),
        ort.InferenceSession.create(MODEL_URL),
      ]);
      classes = meta.classes;
      focusName = meta.focus;
      session = s;
      setStatus("Model siap. Unggah gambar atau pilih contoh.", "ok");
      return s;
    })();
    try {
      return await loading;
    } catch (e) {
      loading = null;
      setStatus("Gagal memuat model: " + e.message, "err");
      throw e;
    }
  }

  /* ---------- preprocessing: letterbox 640 ---------- */
  function letterbox(img) {
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    const scale = Math.min(INPUT / w, INPUT / h);
    const nw = Math.round(w * scale);
    const nh = Math.round(h * scale);
    const padX = Math.floor((INPUT - nw) / 2);
    const padY = Math.floor((INPUT - nh) / 2);

    const c = document.createElement("canvas");
    c.width = INPUT;
    c.height = INPUT;
    const g = c.getContext("2d");
    g.fillStyle = "rgb(114,114,114)";
    g.fillRect(0, 0, INPUT, INPUT);
    g.imageSmoothingQuality = "high";
    g.drawImage(img, 0, 0, w, h, padX, padY, nw, nh);

    const px = g.getImageData(0, 0, INPUT, INPUT).data;
    const data = new Float32Array(3 * INPUT * INPUT);
    const plane = INPUT * INPUT;
    for (let i = 0, p = 0; i < px.length; i += 4, p++) {
      data[p] = px[i] / 255;
      data[plane + p] = px[i + 1] / 255;
      data[2 * plane + p] = px[i + 2] / 255;
    }
    return { data, scale, padX, padY, w, h };
  }

  /* ---------- decode + NMS ---------- */
  function iou(a, b) {
    const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
    const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return uni <= 0 ? 0 : inter / uni;
  }

  function decode(out, lb, conf) {
    const nc = classes.length;
    const stride = out.length / (nc + 4); // 8400 = total / (4 box + nc kelas)
    const boxes = [];
    for (let i = 0; i < stride; i++) {
      let best = 0, bestC = -1;
      for (let c = 4; c < nc + 4; c++) {
        const s = out[c * stride + i];
        if (s > best) { best = s; bestC = c - 4; }
      }
      if (best < conf) continue;
      const cx = out[i] / lb.scale - lb.padX / lb.scale;
      const cy = out[stride + i] / lb.scale - lb.padY / lb.scale;
      const bw = out[2 * stride + i] / lb.scale;
      const bh = out[3 * stride + i] / lb.scale;
      boxes.push({
        x1: Math.max(0, cx - bw / 2), y1: Math.max(0, cy - bh / 2),
        x2: Math.min(lb.w, cx + bw / 2), y2: Math.min(lb.h, cy + bh / 2),
        conf: best, cls: bestC,
      });
    }
    // class-aware greedy NMS
    boxes.sort((a, b) => b.conf - a.conf);
    const keep = [];
    const dead = new Set();
    for (let i = 0; i < boxes.length && keep.length < MAX_DET; i++) {
      if (dead.has(i)) continue;
      keep.push(boxes[i]);
      for (let j = i + 1; j < boxes.length; j++) {
        if (dead.has(j) || boxes[j].cls !== boxes[i].cls) continue;
        if (iou(boxes[i], boxes[j]) > IOU_NMS) dead.add(j);
      }
    }
    return keep;
  }

  /* ---------- rendering ---------- */
  function draw(dets) {
    const img = currentImage;
    if (!img) return;
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    canvas.width = w;
    canvas.height = h;
    canvas.style.display = "block";
    ctx.drawImage(img, 0, 0);

    const lw = Math.max(2, Math.round(w / 260));
    const fs = Math.max(13, Math.round(w / 42));
    ctx.font = "700 " + fs + "px system-ui, sans-serif";
    ctx.textBaseline = "top";

    dets.forEach((d) => {
      const focus = classes[d.cls] === focusName;
      const color = focus ? "#d97706" : COLORS[d.cls % COLORS.length];
      ctx.lineWidth = focus ? lw + 1.5 : lw;
      ctx.strokeStyle = color;
      ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);

      const label = (focus ? "★ " : "") + classes[d.cls] + " " + Math.round(d.conf * 100) + "%";
      const tw = ctx.measureText(label).width;
      const ty = d.y1 - fs - 6 < 0 ? d.y1 + 4 : d.y1 - fs - 6;
      ctx.fillStyle = color;
      ctx.fillRect(d.x1, ty, tw + 12, fs + 6);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, d.x1 + 6, ty + 3);
    });
  }

  function renderList(dets) {
    listEl.innerHTML = "";
    if (!dets.length) {
      listEl.innerHTML = '<li style="border-style:dashed">Tidak ada objek di atas threshold</li>';
      return;
    }
    dets.forEach((d) => {
      const name = classes[d.cls];
      const focus = name === focusName;
      const li = document.createElement("li");
      if (focus) li.className = "focus";
      const left = document.createElement("span");
      left.textContent = (focus ? "★ " : "") + name;
      const right = document.createElement("span");
      right.className = "conf";
      right.textContent = (d.conf * 100).toFixed(1) + "%";
      li.append(left, right);
      listEl.append(li);
    });

    // hook opsional: ?selftest=1 → lapor hasil ke server (dipakai verifikasi headless)
    if (location.search.indexOf("selftest") !== -1) {
      const summary = dets.map((d) => classes[d.cls] + ":" + d.conf.toFixed(2)).join(",");
      fetch("/__selftest__?n=" + dets.length + "&dets=" + encodeURIComponent(summary)).catch(() => {});
    }
  }

  async function run() {
    if (!currentImage || !lastOutput) return;
    const conf = parseFloat(confRange.value);
    const lb = lastLb;
    const dets = decode(lastOutput, lb, conf);
    draw(dets);
    renderList(dets);
    setStatus(
      currentImage.naturalWidth + "×" + currentImage.naturalHeight +
      " · " + dets.length + " objek · conf ≥ " + conf.toFixed(2), "ok");
  }

  async function process(img) {
    currentImage = img;
    setStatus("Memuat model…", "loading");
    try {
      const s = await ensureModel();
      setStatus("Inferensi berjalan…", "loading");
      await new Promise((r) => setTimeout(r, 10)); // biar status ke-render
      const lb = letterbox(img);
      const tensor = new ort.Tensor("float32", lb.data, [1, 3, INPUT, INPUT]);
      const res = await s.run({ images: tensor });
      const out = res[Object.keys(res)[0]].data;
      lastOutput = out;
      lastLb = lb;
      await run();
    } catch (e) {
      console.error(e);
      setStatus("Gagal: " + e.message, "err");
    }
  }

  function loadFromFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => { URL.revokeObjectURL(url); process(img); };
    img.onerror = () => setStatus("File gambar tidak bisa dibaca.", "err");
    img.src = url;
  }

  function loadFromURL(url) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => process(img);
    img.onerror = () => setStatus("Contoh gambar gagal dimuat.", "err");
    img.src = url;
  }

  /* ---------- events ---------- */
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener("change", () => loadFromFile(fileInput.files[0]));

  ["dragover", "dragenter"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.remove("drag"); }));
  dropZone.addEventListener("drop", (e) => loadFromFile(e.dataTransfer.files[0]));

  confRange.addEventListener("input", () => {
    confVal.textContent = parseFloat(confRange.value).toFixed(2);
    if (lastOutput) run();
  });

  $("btn-sample-1").addEventListener("click", () => loadFromURL("assets/img/sample_1.jpg"));
  $("btn-sample-2").addEventListener("click", () => loadFromURL("assets/img/sample_2.jpg"));
  $("btn-sample-3").addEventListener("click", () => loadFromURL("assets/img/sample_3.jpg"));
  $("btn-clear").addEventListener("click", () => {
    currentImage = null; lastOutput = null; lastLb = null;
    canvas.style.display = "none";
    listEl.innerHTML = '<li style="border-style:dashed">Belum ada gambar diproses</li>';
    setStatus("Model siap. Unggah gambar atau pilih contoh.", "ok");
  });

  // mulai load model sejak awal (prefetch)
  ensureModel().catch(() => {});

  // mode selftest: proses contoh otomatis begitu model siap
  if (location.search.indexOf("selftest") !== -1) {
    ensureModel()
      .then(() => loadFromURL("assets/img/sample_1.jpg"))
      .catch(() => {});
  }
})();
