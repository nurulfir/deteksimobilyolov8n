/* charts.js: memuat data/*.json lalu merender tabel & grafik per halaman */
(function () {
  "use strict";

  const page = document.body.dataset.page;
  const COLOR = {
    accent: "#ff6b1a", steel: "#4c9be8", gray: "#8a94a6",
    ink: "#e9edf4", muted: "#98a2b3",
    grid: "rgba(255,255,255,.07)", border: "rgba(255,255,255,.14)",
  };

  if (window.Chart) {
    Chart.defaults.font.family = "'Inter','Segoe UI',system-ui,sans-serif";
    Chart.defaults.color = COLOR.muted;
    Chart.defaults.borderColor = COLOR.grid;
  }

  function fmt(v) {
    if (v === undefined || v === null) return "…";
    return Number(v).toLocaleString("id-ID", { minimumFractionDigits: 3, maximumFractionDigits: 4 });
  }

  async function loadJSON(url) {
    const r = await fetch(url, { cache: "no-cache" });
    if (!r.ok) throw new Error(url + " → HTTP " + r.status);
    return r.json();
  }

  function el(tag, attrs, text) {
    const n = document.createElement(tag);
    if (attrs) for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function baseOpts(title) {
    return {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: {
            boxWidth: 14, font: { size: 12 },
            color: COLOR.ink, usePointStyle: false,
          },
        },
        title: title ? { display: true, text: title, font: { size: 13 }, color: COLOR.ink } : undefined,
        tooltip: {
          backgroundColor: "#1a2131",
          borderColor: COLOR.border,
          borderWidth: 1,
          titleColor: COLOR.ink,
          bodyColor: "#c3cbd9",
          padding: 10,
          callbacks: { label: (c) => " " + c.dataset.label + ": " + fmt(c.parsed.y) },
        },
      },
      scales: {
        x: {
          ticks: { maxRotation: 60, font: { size: 11 }, color: COLOR.muted },
          grid: { color: COLOR.grid },
          border: { color: COLOR.border },
        },
        y: {
          beginAtZero: true,
          ticks: { font: { size: 11 }, color: COLOR.muted, callback: (v) => fmt(v) },
          grid: { color: COLOR.grid },
          border: { color: COLOR.border },
        },
      },
    };
  }

  async function initHome() {
    const [m, p] = await Promise.all([
      loadJSON("data/metrics.json"),
      loadJSON("data/per_class.json"),
    ]);
    const main = m.main;
    document.getElementById("m-precision").textContent = fmt(main.precision);
    document.getElementById("m-recall").textContent = fmt(main.recall);
    document.getElementById("m-map50").textContent = fmt(main.map50);
    document.getElementById("m-map5095").textContent = fmt(main.map5095);

    const metrics = [
      ["Precision", "precision"], ["Recall", "recall"],
      ["mAP@0.5", "map50"], ["mAP@0.5:0.95", "map5095"],
    ];
    new Chart(document.getElementById("chart-compare"), {
      type: "bar",
      data: {
        labels: metrics.map((x) => x[0]),
        datasets: [
          { label: "Pra-latih (COCO)", data: metrics.map((x) => m.main[x[1]]), backgroundColor: COLOR.accent, borderRadius: 6 },
          { label: "From scratch", data: metrics.map((x) => m.baseline[x[1]]), backgroundColor: COLOR.gray, borderRadius: 6 },
        ],
      },
      options: {
        ...baseOpts(),
        indexAxis: "y",
        scales: {
          x: {
            beginAtZero: true, max: 1,
            ticks: { callback: (v) => v.toFixed(2), color: COLOR.muted },
            grid: { color: COLOR.grid },
            border: { color: COLOR.border },
          },
          y: {
            ticks: { font: { size: 12 }, color: COLOR.ink },
            grid: { color: COLOR.grid },
            border: { color: COLOR.border },
          },
        },
      },
    });
    void p;
  }

  async function initEvaluation() {
    const [m, per] = await Promise.all([
      loadJSON("data/metrics.json"),
      loadJSON("data/per_class.json"),
    ]);

    const tb = document.getElementById("table-overall");
    tb.innerHTML = "";
    [["main", "main-model"], ["baseline", ""]].forEach(([key, cls]) => {
      const r = m[key];
      const tr = el("tr", cls ? { class: cls } : null);
      tr.append(
        el("td", null, r.label),
        el("td", { class: "num" }, fmt(r.precision)),
        el("td", { class: "num" }, fmt(r.recall)),
        el("td", { class: "num" }, fmt(r.map50)),
        el("td", { class: "num" }, fmt(r.map5095)),
      );
      tb.append(tr);
    });

    const tp = document.getElementById("table-perclass");
    tp.innerHTML = "";
    per.forEach((c) => {
      const tr = el("tr", c.focus ? { class: "focus-row" } : null);
      tr.append(
        el("td", null, c.class),
        el("td", { class: "num" }, fmt(c.precision)),
        el("td", { class: "num" }, fmt(c.recall)),
        el("td", { class: "num" }, fmt(c.map50)),
        el("td", { class: "num" }, fmt(c.map5095)),
      );
      tp.append(tr);
    });

    const labels = per.map((c) => c.class);
    const mk = (key, label, color) => {
      const opts = baseOpts();
      opts.plugins.legend.display = false;
      opts.plugins.tooltip.callbacks = { label: (c) => " " + label + ": " + fmt(c.parsed.y) };
      opts.scales.x.ticks = { autoSkip: false, maxRotation: 70, font: { size: 10 }, color: COLOR.muted };
      opts.scales.x.grid = { color: COLOR.grid };
      opts.scales.x.border = { color: COLOR.border };
      opts.scales.y.max = 1;
      opts.scales.y.ticks = { callback: (v) => v.toFixed(2), color: COLOR.muted };
      opts.scales.y.grid = { color: COLOR.grid };
      opts.scales.y.border = { color: COLOR.border };
      return new Chart(document.getElementById(key), {
        type: "bar",
        data: {
          labels,
          datasets: [{ label, data: per.map((c) => c[key]), backgroundColor: color, borderRadius: 5 }],
        },
        options: opts,
      });
    };
    mk("chart-perclass-map", "mAP@0.5", per.map((c) => (c.focus ? COLOR.accent : COLOR.steel)));
    mk("chart-perclass-recall", "Recall", per.map((c) => (c.focus ? COLOR.accent : COLOR.steel)));
  }

  async function initTraining() {
    const ep = await loadJSON("data/epochs.json");

    const labels = ep.map((e) => "E" + e.epoch);
    const line = (label, data, color, dashed) => ({
      label, data, borderColor: color, backgroundColor: color,
      borderWidth: 2, pointRadius: 0, tension: .25, borderDash: dashed ? [6, 4] : undefined,
    });
    const lineOpts = (max) => {
      const o = baseOpts();
      o.scales.x.ticks = { maxTicksLimit: 11, color: COLOR.muted };
      o.scales.x.grid = { color: COLOR.grid };
      o.scales.x.border = { color: COLOR.border };
      o.scales.y.grid = { color: COLOR.grid };
      o.scales.y.border = { color: COLOR.border };
      o.scales.y.ticks = { color: COLOR.muted, callback: (v) => fmt(v) };
      if (max) {
        o.scales.y.max = max;
        o.scales.y.ticks = { color: COLOR.muted, callback: (v) => v.toFixed(2) };
      }
      return o;
    };

    new Chart(document.getElementById("chart-loss"), {
      type: "line",
      data: { labels, datasets: [
        line("Train box", ep.map((e) => e.train_box), COLOR.accent),
        line("Val box", ep.map((e) => e.val_box), COLOR.accent, true),
        line("Train cls", ep.map((e) => e.train_cls), COLOR.steel),
        line("Val cls", ep.map((e) => e.val_cls), COLOR.steel, true),
      ] },
      options: lineOpts(0),
    });

    new Chart(document.getElementById("chart-map"), {
      type: "line",
      data: { labels, datasets: [
        line("mAP@0.5", ep.map((e) => e.map50), COLOR.accent),
        line("mAP@0.5:0.95", ep.map((e) => e.map5095), COLOR.steel),
      ] },
      options: lineOpts(1),
    });

    new Chart(document.getElementById("chart-pr"), {
      type: "line",
      data: { labels, datasets: [
        line("Precision", ep.map((e) => e.precision), COLOR.accent),
        line("Recall", ep.map((e) => e.recall), COLOR.steel),
      ] },
      options: lineOpts(1),
    });

    new Chart(document.getElementById("chart-lr"), {
      type: "line",
      data: { labels, datasets: [line("lr/pg0", ep.map((e) => +(e.lr0 ?? e.lr_pg0 ?? 0)), COLOR.gray)] },
      options: lineOpts(0),
    });

    const top = [...ep].sort((a, b) => b.map5095 - a.map5095).slice(0, 8);
    const tb = document.getElementById("table-best-epochs");
    tb.innerHTML = "";
    top.forEach((e, i) => {
      const tr = el("tr", i === 0 ? { class: "main-model" } : null);
      tr.append(
        el("td", { class: "num" }, String(e.epoch)),
        el("td", { class: "num" }, fmt(e.val_box)),
        el("td", { class: "num" }, fmt(e.val_cls)),
        el("td", { class: "num" }, fmt(e.precision)),
        el("td", { class: "num" }, fmt(e.recall)),
        el("td", { class: "num" }, fmt(e.map50)),
        el("td", { class: "num" }, fmt(e.map5095)),
      );
      tb.append(tr);
    });
  }

  const inits = { home: initHome, evaluation: initEvaluation, training: initTraining };
  const fn = inits[page];
  if (fn) {
    fn().catch((err) => {
      console.error(err);
      document.querySelectorAll("tbody").forEach((t) => {
        if (t.textContent.includes("Memuat")) t.innerHTML = "<tr><td>Gagal memuat data: " + err.message + "</td></tr>";
      });
      document.querySelectorAll(".metric-value").forEach((n) => {
        if (n.textContent.trim() === "…") n.textContent = "n/a";
      });
      const main = document.querySelector("main");
      if (main && !document.querySelector(".load-error")) {
        const p = document.createElement("p");
        p.className = "note warn load-error";
        p.setAttribute("role", "alert");
        p.textContent = "Data metrik gagal dimuat: " + err.message;
        main.prepend(p);
      }
    });
  }
})();
