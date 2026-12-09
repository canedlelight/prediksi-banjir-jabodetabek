/*
 * app.js — antarmuka Siaga Banjir Jabodetabek
 *   - pencarian kota / kabupaten / kecamatan (dengan saran & navigasi keyboard)
 *   - peta Leaflet: setiap kecamatan diwarnai menurut tingkat risiko, wilayah yang dicari disorot
 *   - cuaca terkini/prakiraan per jam dari Open-Meteo, atau simulasi hujan manual
 *   - panel hasil (peluang 5 kelas, faktor pendorong) & tabel peringkat
 * Model & data: window.MODEL_MNLR, window.WILAYAH (dibuat oleh ekspor_web_mnlr.py), window.MNLR (mnlr.js)
 */
(function () {
  "use strict";

  const MODEL = window.MODEL_MNLR;
  const WIL = window.WILAYAH;
  const MN = window.MNLR;

  const WARNA = ["#d9dde3", "#f08a4b", "#d95a2b", "#b0321e", "#701a12"];   // = --risk-0..4 di CSS
  const NAMA_PENDEK = ["Aman", "Rendah", "Sedang", "Tinggi", "Sangat tinggi"];
  const VAR_DASAR = ["precipitation", "relative_humidity_2m", "surface_pressure"];
  const FORECAST_URL = "https://api.open-meteo.com/v1/forecast";
  const MAKS_LOKASI_PER_REQUEST = 50;
  const CACHE_MENIT = 30;
  const BARIS_AWAL_TABEL = 10;

  const KELOMPOK_FAKTOR = [
    { nama: "Curah hujan", cocok: (f) => f.startsWith("rain_") },
    { nama: "Kelembapan udara", cocok: (f) => f.startsWith("rh_") },
    { nama: "Tekanan udara", cocok: (f) => f.startsWith("pressure_") },
    { nama: "Kelembapan tanah", cocok: (f) => f.startsWith("soil_moisture") },
    { nama: "Aliran permukaan (runoff)", cocok: (f) => f.includes("runoff") },
    { nama: "Elevasi tanah", cocok: (f) => f.startsWith("elev") },
    { nama: "Jarak ke sungai/kanal", cocok: (f) => f.startsWith("dist_") },
    { nama: "Jam & musim", cocok: (f) => f.startsWith("hour_") || f.startsWith("month_") },
  ];

  const LABEL_FITUR = {
    rain_1h: "Hujan 1 jam", rain_sum_3h: "Hujan 3 jam", rain_sum_6h: "Hujan 6 jam",
    rain_sum_12h: "Hujan 12 jam", rain_sum_24h: "Hujan 24 jam", rain_sum_48h: "Hujan 48 jam",
    rain_sum_72h: "Hujan 72 jam", rain_max_6h: "Hujan maks. per jam (6 jam)",
    rain_max_24h: "Hujan maks. per jam (24 jam)", rh_2m: "Kelembapan relatif",
    rh_mean_24h: "Kelembapan rata-rata 24 jam", pressure_hpa: "Tekanan permukaan",
    pressure_chg_6h: "Perubahan tekanan 6 jam", pressure_chg_24h: "Perubahan tekanan 24 jam",
    soil_moisture_0_to_7cm: "Kelembapan tanah", soil_moisture_0_to_7cm_mean_24h: "Kelembapan tanah 24 jam",
    soil_moisture_0_to_7cm_mean_72h: "Kelembapan tanah 72 jam", runoff: "Runoff",
    elevation_m: "Elevasi", elev_rel_500m: "Elevasi relatif 500 m", elev_diff_min_500m: "Selisih elevasi minimum 500 m",
    dist_sungai_m: "Jarak ke sungai", dist_kanal_m: "Jarak ke kanal", dist_waterway_min_m: "Jarak ke saluran air terdekat",
    hour_sin: "Jam (sin)", hour_cos: "Jam (cos)", month_sin: "Bulan (sin)", month_cos: "Bulan (cos)",
  };
  const label = (f) => LABEL_FITUR[f] || f;

  const $ = (sel) => document.querySelector(sel);
  const el = (tag, attrs, html) => {
    const e = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([k, v]) => e.setAttribute(k, v));
    if (html !== undefined) e.innerHTML = html;
    return e;
  };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n, d = 0) => (Number.isFinite(n)
    ? n.toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d }) : "—");
  const pct = (p) => `${fmt(p * 100, 0)}%`;
  const fmtWaktu = new Intl.DateTimeFormat("id-ID", {
    timeZone: "Asia/Jakarta", weekday: "long", day: "numeric", month: "long",
    hour: "2-digit", minute: "2-digit",
  });

  const state = {
    mode: "terkini",
    offsetJam: 0,
    cuaca: null,          // {waktu: Date[], sel: Map(key -> deret per jam), optTersedia: string[], diambil: Date}
    hasil: new Map(),     // id wilayah -> hasil gabungan
    waktuPrediksi: null,
    pilihan: null,        // {jenis: "wilayah"|"kota", id}
    tampilSemua: false,
  };

  // ------------------------------------------------------------------ //
  // Validasi data
  // ------------------------------------------------------------------ //
  function tampilkanGalatData() {
    const hilang = [!MODEL && "data/model_mnlr.js", !WIL && "data/wilayah.js", !MN && "js/mnlr.js",
      !window.L && "vendor/leaflet/leaflet.js"].filter(Boolean);
    const box = el("div", { class: "galat-data", role: "alert" },
      `<strong>Data belum lengkap:</strong> ${hilang.map((h) => `<code>${esc(h)}</code>`).join(", ")} tidak ditemukan.<br>
       Latih model lalu jalankan <code>python ekspor_web_mnlr.py</code> dari folder proyek untuk membuat file data website.`);
    $("#prediksi").insertBefore(box, $("#prediksi .alat"));
    setStatus("Prediksi tidak tersedia sampai data model diekspor.", true);
  }

  // ------------------------------------------------------------------ //
  // Indeks wilayah & pencarian
  // ------------------------------------------------------------------ //
  const wilayah = new Map();   // id -> kecamatan / wilayah sisa
  const kota = new Map();      // id -> kota/kabupaten
  let indeksCari = [];

  function normal(s) {
    return String(s).toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "")
      .replace(/\b(kecamatan|kec\.|kota administrasi|kota|kabupaten|kab\.|kab)\s+/g, "")
      .replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();
  }

  function bangunIndeks() {
    WIL.kecamatan.forEach((k) => wilayah.set(k.id, k));
    WIL.kota.forEach((k) => kota.set(k.id, k));
    indeksCari = [];
    WIL.kota.forEach((k) => indeksCari.push({
      jenis: "kota", id: k.id, nama: k.nama, kunci: normal(k.nama),
      meta: `Kota/Kabupaten · ${k.kecamatan.length} wilayah`,
    }));
    WIL.kecamatan.forEach((k) => {
      if (k.jenis === "sisa") {
        (k.alias || []).forEach((a) => indeksCari.push({
          jenis: "wilayah", id: k.id, nama: a, kunci: normal(a),
          meta: `Kecamatan di ${k.kota} · ditampilkan sebagai “${k.nama}”`,
        }));
        if (k.nama !== k.kota) {
          indeksCari.push({ jenis: "wilayah", id: k.id, nama: k.nama, kunci: normal(k.nama), meta: k.kota });
        }
      } else {
        indeksCari.push({ jenis: "wilayah", id: k.id, nama: k.nama, kunci: normal(k.nama), meta: `Kecamatan · ${k.kota}` });
      }
    });
  }

  function cari(teks) {
    const q = normal(teks);
    if (!q) return [];
    const skor = (e) => {
      if (e.kunci === q) return 0;
      if (e.kunci.startsWith(q)) return 1;
      if (e.kunci.split(" ").some((w) => w.startsWith(q))) return 2;
      if (e.kunci.includes(q)) return 3;
      return 9;
    };
    return indeksCari
      .map((e) => ({ e, s: skor(e) }))
      .filter((x) => x.s < 9)
      .sort((a, b) => a.s - b.s || (a.e.jenis === "kota" ? -1 : 0) - (b.e.jenis === "kota" ? -1 : 0)
        || a.e.nama.localeCompare(b.e.nama, "id"))
      .slice(0, 8)
      .map((x) => x.e);
  }

  function pasangPencarian() {
    const input = $("#cari");
    const daftar = $("#saran");
    let hasil = [];
    let aktif = -1;

    const tutup = () => { daftar.hidden = true; input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); aktif = -1; };
    const sorot = (i) => {
      aktif = i;
      [...daftar.children].forEach((li, j) => li.setAttribute("aria-selected", j === i ? "true" : "false"));
      if (i >= 0 && daftar.children[i]) {
        input.setAttribute("aria-activedescendant", daftar.children[i].id);
        daftar.children[i].scrollIntoView({ block: "nearest" });
      }
    };
    const pilihHasil = (e) => {
      input.value = e.nama;
      tutup();
      pilih(e.jenis, e.id, true);
    };

    input.addEventListener("input", () => {
      hasil = cari(input.value);
      daftar.innerHTML = "";
      if (!input.value.trim()) { tutup(); return; }
      if (!hasil.length) {
        daftar.appendChild(el("li", { class: "kosong", role: "option", "aria-disabled": "true", id: "saran-kosong" },
          "Wilayah tidak ditemukan di Jabodetabek."));
      }
      hasil.forEach((e, i) => {
        const li = el("li", { role: "option", id: `saran-${i}`, "aria-selected": "false" },
          `<div class="nama">${esc(e.nama)}</div><div class="meta">${esc(e.meta)}</div>`);
        li.addEventListener("mousedown", (ev) => { ev.preventDefault(); pilihHasil(e); });
        daftar.appendChild(li);
      });
      daftar.hidden = false;
      input.setAttribute("aria-expanded", "true");
      aktif = -1;
    });
    input.addEventListener("keydown", (ev) => {
      if (daftar.hidden && ev.key === "ArrowDown") { input.dispatchEvent(new Event("input")); return; }
      if (ev.key === "ArrowDown") { ev.preventDefault(); sorot(Math.min(aktif + 1, hasil.length - 1)); }
      else if (ev.key === "ArrowUp") { ev.preventDefault(); sorot(Math.max(aktif - 1, 0)); }
      else if (ev.key === "Enter") {
        ev.preventDefault();
        const e = hasil[aktif >= 0 ? aktif : 0];
        if (e) pilihHasil(e);
      } else if (ev.key === "Escape") { tutup(); }
    });
    input.addEventListener("blur", () => setTimeout(tutup, 120));
  }

  // ------------------------------------------------------------------ //
  // Peta
  // ------------------------------------------------------------------ //
  let peta, lapisanWilayah, lapisanKota;
  const layerPerId = new Map();

  function gayaWilayah(id) {
    const h = state.hasil.get(id);
    const p = state.pilihan;
    const k = wilayah.get(id);
    const dipilih = p && ((p.jenis === "wilayah" && p.id === id) || (p.jenis === "kota" && kota.get(p.id).kecamatan.includes(id)));
    const redup = p && !dipilih;
    return {
      fillColor: h ? WARNA[h.kelas] : "#c5cad3",
      fillOpacity: h ? (redup ? 0.45 : 0.78) : 0.25,
      color: dipilih ? "#0c1222" : "#ffffff",
      weight: dipilih ? (p.jenis === "wilayah" ? 3 : 2) : 0.8,
      opacity: 1,
      fillRule: k && k.jenis === "sisa" ? "evenodd" : "nonzero",
    };
  }

  function teksTooltip(id) {
    const k = wilayah.get(id);
    const h = state.hasil.get(id);
    const risiko = h ? `${NAMA_PENDEK[h.kelas]} · potensi ${pct(h.potensi)}` : "menunggu data cuaca";
    return `<strong>${esc(k.nama)}</strong><br>${esc(k.kota)}<br>Risiko: ${risiko}`;
  }

  function siapkanPeta() {
    peta = L.map("peta", { zoomSnap: 0.5, minZoom: 8, maxZoom: 16 });
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">kontributor OpenStreetMap</a>',
    }).addTo(peta);

    // wilayah sisa digambar lebih dulu (paling bawah); kecamatan di atasnya
    const urut = [...WIL.kecamatan].sort((a, b) => (a.jenis === "sisa" ? -1 : 0) - (b.jenis === "sisa" ? -1 : 0));
    lapisanWilayah = L.geoJSON({
      type: "FeatureCollection",
      features: urut.map((k) => ({ type: "Feature", properties: { id: k.id }, geometry: k.geojson })),
    }, {
      style: (f) => gayaWilayah(f.properties.id),
      onEachFeature: (f, layer) => {
        const id = f.properties.id;
        layerPerId.set(id, layer);
        layer.bindTooltip(() => teksTooltip(id), { sticky: true, className: "tip" });
        layer.on({
          mouseover: () => layer.setStyle({ weight: 2.5, color: "#0c1222" }),
          mouseout: () => layer.setStyle(gayaWilayah(id)),
          click: () => pilih("wilayah", id, false),
        });
      },
    }).addTo(peta);

    lapisanKota = L.geoJSON({
      type: "FeatureCollection",
      features: WIL.kota.map((k) => ({ type: "Feature", properties: { id: k.id }, geometry: k.geojson })),
    }, { style: { color: "#2b3445", weight: 1.4, opacity: 0.8, fill: false }, interactive: false }).addTo(peta);

    peta.fitBounds(lapisanWilayah.getBounds(), { padding: [10, 10] });

    const legenda = L.control({ position: "bottomright" });
    legenda.onAdd = () => {
      const div = L.DomUtil.create("div", "legenda");
      div.setAttribute("aria-label", "Legenda tingkat risiko");
      const rentang = ["< 5 cm", "5–30 cm", "30–70 cm", "70–150 cm", "≥ 150 cm"];
      div.innerHTML = `<strong>Tingkat risiko</strong>${NAMA_PENDEK.map((n, i) =>
        `<div class="baris"><span class="kotak" style="background:${WARNA[i]}"></span>${n} <span class="rentang">(${rentang[i]})</span></div>`).join("")}
        <div class="waktu" id="legendaWaktu"></div>`;
      return div;
    };
    legenda.addTo(peta);
  }

  function perbaruiPeta() {
    layerPerId.forEach((layer, id) => layer.setStyle(gayaWilayah(id)));
    const p = state.pilihan;
    if (p && p.jenis === "wilayah") layerPerId.get(p.id).bringToFront();
    if (p && p.jenis === "kota") kota.get(p.id).kecamatan.forEach((id) => layerPerId.get(id).bringToFront());
    lapisanKota.bringToFront();
    const lw = document.getElementById("legendaWaktu");
    if (lw && state.waktuPrediksi) {
      lw.textContent = (state.mode === "simulasi" ? "Simulasi hujan · " : "") + fmtWaktu.format(state.waktuPrediksi) + " WIB";
    }
  }

  function zoomKe(bbox) {
    const [s, w, n, e] = bbox;
    peta.flyToBounds([[s, w], [n, e]], { padding: [24, 24], maxZoom: 13, duration: 0.6 });
  }

  // ------------------------------------------------------------------ //
  // Data cuaca
  // ------------------------------------------------------------------ //
  function daftarSel() {
    const sel = new Map();
    WIL.kecamatan.forEach((k) => k.titik.forEach((t) => sel.set(t.sel.join(","), t.sel)));
    return [...sel.values()];
  }

  const jamUtc = (d) => d.toISOString().slice(0, 13) + ":00";

  async function ambilBagian(sel, vars) {
    const url = `${FORECAST_URL}?latitude=${sel.map((s) => s[0]).join(",")}&longitude=${sel.map((s) => s[1]).join(",")}`
      + `&hourly=${vars.join(",")}&past_days=4&forecast_days=2&timezone=GMT`;
    const r = await fetch(url);
    if (!r.ok) {
      let alasan = `HTTP ${r.status}`;
      try { alasan = (await r.json()).reason || alasan; } catch (_) { /* abaikan */ }
      const err = new Error(alasan);
      err.status = r.status;
      throw err;
    }
    const js = await r.json();
    return Array.isArray(js) ? js : [js];
  }

  async function ambilCuaca(paksa) {
    const sel = daftarSel();
    const opt = MODEL.opt_vars || [];
    const kunciCache = `cuaca:${jamUtc(new Date())}:${opt.join(",")}:${sel.length}`;
    if (!paksa) {
      try {
        const c = JSON.parse(sessionStorage.getItem(kunciCache) || "null");
        if (c && Date.now() - c.diambil < CACHE_MENIT * 60000) return dariMentah(c, sel);
      } catch (_) { /* sessionStorage tidak tersedia */ }
    }
    let vars = VAR_DASAR.concat(opt);
    let optTersedia = opt.slice();
    const mentah = [];
    for (let i = 0; i < sel.length; i += MAKS_LOKASI_PER_REQUEST) {
      const bagian = sel.slice(i, i + MAKS_LOKASI_PER_REQUEST);
      setStatus(`Mengambil data cuaca Open-Meteo (${Math.min(i + bagian.length, sel.length)}/${sel.length} sel grid)…`);
      let hasil;
      try {
        hasil = await ambilBagian(bagian, vars);
      } catch (err) {
        if (err.status === 400 && optTersedia.length) {      // variabel opsional ditolak -> ulang tanpa itu
          vars = VAR_DASAR.slice();
          optTersedia = [];
          hasil = await ambilBagian(bagian, vars);
        } else {
          throw err;
        }
      }
      hasil.forEach((h) => mentah.push(h.hourly));
    }
    const data = { diambil: Date.now(), hourly: mentah, optTersedia };
    try { sessionStorage.setItem(kunciCache, JSON.stringify(data)); } catch (_) { /* penuh */ }
    return dariMentah(data, sel);
  }

  function dariMentah(data, sel) {
    const peta_ = new Map();
    sel.forEach((s, i) => peta_.set(s.join(","), data.hourly[i]));
    const waktu = data.hourly[0].time.map((t) => new Date(t + ":00Z"));
    return { waktu, sel: peta_, optTersedia: data.optTersedia, diambil: new Date(data.diambil) };
  }

  /** Deret 72 jam buatan untuk mode simulasi; indeks target = 71. */
  function deretSimulasi(h1, h24, h72) {
    const p = new Array(72).fill(0);
    for (let i = 0; i < 48; i++) p[i] = (h72 - h24) / 48;
    for (let i = 48; i < 71; i++) p[i] = (h24 - h1) / 23;
    p[71] = h1;
    const kosong = new Array(72).fill(null);
    return { precipitation: p, relative_humidity_2m: kosong, surface_pressure: kosong };
  }

  function bacaSimulasi() {
    const baca = (id) => Math.max(0, parseFloat($(id).value) || 0);
    let h1 = baca("#hujan1"), h24 = baca("#hujan24"), h72 = baca("#hujan72");
    const catatan = [];
    if (h24 < h1) { h24 = h1; catatan.push("total 24 jam disamakan dengan hujan 1 jam"); }
    if (h72 < h24) { h72 = h24; catatan.push("total 72 jam disamakan dengan total 24 jam"); }
    return { h1, h24, h72, catatan };
  }

  // ------------------------------------------------------------------ //
  // Prediksi
  // ------------------------------------------------------------------ //
  function hitungSemua() {
    let idx, deretSim = null, waktu;
    if (state.mode === "simulasi") {
      const s = bacaSimulasi();
      deretSim = deretSimulasi(s.h1, s.h24, s.h72);
      idx = 71;
      waktu = new Date();
      setStatus(s.catatan.length ? `Catatan: ${s.catatan.join("; ")}.` :
        "Simulasi: kelembapan & tekanan udara memakai nilai tengah data latih.");
    } else {
      if (!state.cuaca) return;
      const now = new Date();
      now.setUTCMinutes(0, 0, 0);
      waktu = new Date(now.getTime() + state.offsetJam * 3600000);
      idx = state.cuaca.waktu.findIndex((t) => t.getTime() === waktu.getTime());
      if (idx < 72) {
        setStatus("Data cuaca untuk waktu tersebut belum tersedia; coba perbarui.", true);
        return;
      }
      setStatus(`Cuaca Open-Meteo diambil ${fmtWaktu.format(state.cuaca.diambil)} WIB · ${state.cuaca.sel.size} sel grid.`);
    }
    state.waktuPrediksi = waktu;
    const fWaktu = MN.fiturWaktu(waktu);
    const opt = MODEL.opt_vars || [];

    state.hasil.clear();
    WIL.kecamatan.forEach((k) => {
      const perTitik = k.titik.map((t) => {
        const deret = deretSim || state.cuaca.sel.get(t.sel.join(","));
        const fc = MN.fiturCuaca(deret, idx, opt);
        const pr = MN.prediksi(MODEL, Object.assign({}, t.geo, fc, fWaktu));
        pr.cuaca = fc;
        pr.geo = t.geo;
        return pr;
      });
      state.hasil.set(k.id, ringkasWilayah(perTitik));
    });
    WIL.kota.forEach((kt) => {
      const semua = kt.kecamatan.flatMap((id) => state.hasil.get(id).titik);
      state.hasil.set(kt.id, ringkasWilayah(semua));
    });

    perbaruiPeta();
    isiTabel();
    if (state.pilihan) tampilkanHasil();
  }

  function rata(xs) {
    const v = xs.filter(Number.isFinite);
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN;
  }

  function ringkasWilayah(perTitik) {
    const g = MN.gabung(MODEL, perTitik);
    g.titik = perTitik;
    g.hujan1 = rata(perTitik.map((p) => p.cuaca.rain_1h));
    g.hujan24 = rata(perTitik.map((p) => p.cuaca.rain_sum_24h));
    g.hujan72 = rata(perTitik.map((p) => p.cuaca.rain_sum_72h));
    g.elevasi = rata(perTitik.map((p) => p.geo.elevation_m));
    g.elevasiMin = Math.min(...perTitik.map((p) => p.geo.elevation_m).filter(Number.isFinite));
    g.jarakAir = rata(perTitik.map((p) => p.geo.dist_waterway_min_m));
    g.diimputasi = [...new Set(perTitik.flatMap((p) => p.diimputasi))];
    return g;
  }

  /** Kontribusi per kelompok faktor (rata-rata titik) terhadap kelas banjir paling mungkin vs Aman. */
  function faktorPendorong(g) {
    let target = 1;
    for (let k = 2; k < g.proba.length; k++) if (g.proba[k] > g.proba[target]) target = k;
    const total = new Map();
    g.titik.forEach((t) => MN.kontribusi(MODEL, t.z, target).forEach(({ fitur, nilai }) => {
      const kel = KELOMPOK_FAKTOR.find((x) => x.cocok(fitur));
      const nama = kel ? kel.nama : label(fitur);
      total.set(nama, (total.get(nama) || 0) + nilai / g.titik.length);
    }));
    return { target, daftar: [...total.entries()].map(([nama, nilai]) => ({ nama, nilai }))
      .sort((a, b) => Math.abs(b.nilai) - Math.abs(a.nilai)) };
  }

  // ------------------------------------------------------------------ //
  // Tampilan hasil
  // ------------------------------------------------------------------ //
  function pilih(jenis, id, zoom) {
    state.pilihan = { jenis, id };
    const obj = jenis === "kota" ? kota.get(id) : wilayah.get(id);
    if (zoom || jenis === "kota") zoomKe(obj.bbox);
    perbaruiPeta();
    tampilkanHasil();
  }

  function tampilkanHasil() {
    const box = $("#hasil");
    const p = state.pilihan;
    const obj = p.jenis === "kota" ? kota.get(p.id) : wilayah.get(p.id);
    const g = state.hasil.get(p.id);
    const subjudul = p.jenis === "kota" ? `Kota/Kabupaten · ${obj.kecamatan.length} wilayah`
      : obj.jenis === "sisa" ? obj.kota : `Kecamatan · ${obj.kota}`;

    let html = `<h3>${esc(obj.nama)}</h3><div class="sub">${esc(subjudul)}</div>`;
    if (obj.catatan) html += `<div class="catatan-wilayah">${esc(obj.catatan)}</div>`;
    if (!g) {
      box.innerHTML = html + `<p class="kecil">Menunggu data cuaca…</p>`;
      return;
    }
    html += `<span class="badge"><span class="swatch" style="background:${WARNA[g.kelas]}"></span>${esc(MODEL.nama_kelas[g.kelas])}</span>
      <div class="angka-besar">
        <div><div class="v">${pct(g.potensi)}</div><div class="k">Potensi banjir (≥ 5 cm)</div></div>
        <div><div class="v">~${fmt(g.kedalaman, 0)} cm</div><div class="k">Perkiraan kedalaman</div></div>
      </div>`;
    html += MODEL.nama_kelas.map((n, k) => `
      <div class="prob-bar">
        <div class="prob-label"><span>${esc(n)}</span><span>${pct(g.proba[k])}</span></div>
        <div class="bar"><div class="bar-fill" style="width:${(g.proba[k] * 100).toFixed(1)}%;background:${WARNA[k]}"></div></div>
      </div>`).join("");

    html += `<dl class="info-grid">
      <div><dt>Hujan 1 jam</dt><dd>${fmt(g.hujan1, 1)} mm</dd></div>
      <div><dt>Hujan 24 jam</dt><dd>${fmt(g.hujan24, 1)} mm</dd></div>
      <div><dt>Hujan 72 jam</dt><dd>${fmt(g.hujan72, 1)} mm</dd></div>
      <div><dt>Elevasi rata-rata</dt><dd>${fmt(g.elevasi, 0)} mdpl</dd></div>
      <div><dt>Elevasi terendah</dt><dd>${fmt(g.elevasiMin, 0)} mdpl</dd></div>
      <div><dt>Jarak ke saluran air</dt><dd>${fmt(g.jarakAir, 0)} m</dd></div>
    </dl>`;

    const f = faktorPendorong(g);
    if (f.daftar.length) {
      const maks = Math.max(...f.daftar.map((x) => Math.abs(x.nilai)), 1e-9);
      html += `<div class="subjudul">Faktor pendorong</div>
        <ul class="faktor">${f.daftar.slice(0, 5).map((x) => {
          const lebar = (Math.abs(x.nilai) / maks) * 50;
          const naik = x.nilai > 0;
          return `<li><div>${esc(x.nama)}<div class="arah">${naik ? "▲ menaikkan risiko" : "▼ menurunkan risiko"}</div></div>
            <div class="mini" aria-hidden="true"><span style="${naik ? "left:50%" : `right:50%`};width:${lebar.toFixed(1)}%;background:${naik ? "var(--naik)" : "var(--turun)"}"></span></div></li>`;
        }).join("")}</ul>
        <p class="kecil">Dibanding kondisi rata-rata data latih, terhadap peluang kelas “${esc(NAMA_PENDEK[f.target])}” vs “Aman”.</p>`;
    }

    if (p.jenis === "kota") {
      const anggota = obj.kecamatan.map((id) => ({ id, k: wilayah.get(id), h: state.hasil.get(id) }))
        .sort((a, b) => b.h.potensi - a.h.potensi);
      html += `<div class="subjudul">Wilayah paling berisiko</div><ul class="daftar-anggota">${anggota.slice(0, 6).map((a) =>
        `<li><button type="button" data-id="${a.id}"><span class="swatch" style="background:${WARNA[a.h.kelas]}"></span>
          <span class="nm">${esc(a.k.nama)}</span><span class="pct">${pct(a.h.potensi)}</span></button></li>`).join("")}</ul>`;
    }

    const imput = g.diimputasi.filter((c) => state.mode === "terkini" || !c.startsWith("rh_") && !c.startsWith("pressure_"));
    const ket = [
      `${g.titik.length} titik sampel`,
      `${state.mode === "simulasi" ? "simulasi hujan" : "prakiraan Open-Meteo"}, ${fmtWaktu.format(state.waktuPrediksi)} WIB`,
    ];
    if (imput.length) ket.push(`diisi nilai tengah data latih: ${imput.map(label).join(", ")}`);
    html += `<p class="kecil">${esc(ket.join(" · "))}.</p>`;

    box.innerHTML = html;
    box.querySelectorAll(".daftar-anggota button").forEach((b) =>
      b.addEventListener("click", () => pilih("wilayah", b.dataset.id, true)));
  }

  function isiTabel() {
    const tbody = $("#tabelPeringkat tbody");
    const baris = WIL.kecamatan.map((k) => ({ k, h: state.hasil.get(k.id) }))
      .sort((a, b) => b.h.potensi - a.h.potensi);
    const tampil = state.tampilSemua ? baris : baris.slice(0, BARIS_AWAL_TABEL);
    tbody.innerHTML = tampil.map(({ k, h }, i) => `<tr>
      <td class="angka">${i + 1}</td>
      <td><button type="button" class="tautan" data-id="${k.id}">${esc(k.nama)}</button></td>
      <td>${esc(k.kota)}</td>
      <td><span class="risiko"><span class="swatch" style="background:${WARNA[h.kelas]}"></span>${esc(NAMA_PENDEK[h.kelas])}</span></td>
      <td class="angka">${pct(h.potensi)}</td>
      <td class="angka">${fmt(h.hujan24, 1)} mm</td></tr>`).join("");
    tbody.querySelectorAll("button.tautan").forEach((b) => b.addEventListener("click", () => {
      pilih("wilayah", b.dataset.id, true);
      $("#prediksi").scrollIntoView({ behavior: "smooth" });
    }));
    const tombol = $("#tampilSemua");
    tombol.hidden = baris.length <= BARIS_AWAL_TABEL;
    tombol.textContent = state.tampilSemua ? `Tampilkan ${BARIS_AWAL_TABEL} teratas` : `Tampilkan semua (${baris.length})`;
    $("#peringkatSub").textContent = `Urutan ${baris.length} wilayah berdasarkan potensi banjir · `
      + `${state.mode === "simulasi" ? "simulasi hujan" : "cuaca Open-Meteo"}, ${fmtWaktu.format(state.waktuPrediksi)} WIB.`;
  }

  // ------------------------------------------------------------------ //
  // Info model (hero & bagian Model)
  // ------------------------------------------------------------------ //
  function isiInfoModel() {
    const r = MODEL.metrik;
    if (r) {
      $("#statQwk").textContent = fmt(r.qwk, 2);
      $("#statQwkKet").textContent = `baseline ${fmt(r.baseline_qwk, 2)} · 1 = sempurna`;
      $("#statMcc").textContent = fmt(r.mcc, 2);
      $("#statMccKet").textContent = `baseline ${fmt(r.baseline_mcc, 2)} · 1 = sempurna`;
      $("#statLogLoss").textContent = fmt(r.log_loss, 2);
      $("#statLogLossKet").textContent = `baseline ${fmt(r.baseline_log_loss, 2)} · kecil lebih baik`;
      $("#statLaporan").textContent = fmt(r.n_laporan_banjir, 0);
      $("#statPeriode").textContent = `PetaBencana.id, ${r.periode_mulai.slice(0, 4)}–${r.periode_akhir.slice(0, 4)}`;
      $("#tabelMetrik tbody").innerHTML = [
        ["Log Loss (kecil lebih baik)", r.log_loss, r.baseline_log_loss],
        ["QWK (1 = sempurna)", r.qwk, r.baseline_qwk],
        ["MCC (1 = sempurna)", r.mcc, r.baseline_mcc],
      ].map(([n, a, b]) => `<tr><td>${n}</td><td class="angka">${fmt(a, 3)}</td><td class="angka">${fmt(b, 3)}</td></tr>`).join("");
      $("#catatanMetrik").textContent = `Data uji ${fmt(r.n_uji, 0)} sampel (dipisah per hari agar satu kejadian banjir tidak bocor ke data latih), `
        + `data latih ${fmt(r.n_latih, 0)} sampel. Baseline = menebak sebaran kelas data latih.`;
    }
    const rentang = ["< 5 cm", "5–30 cm", "30–70 cm", "70–150 cm", "≥ 150 cm"];
    $("#daftarKelas").innerHTML = MODEL.nama_kelas.map((n, i) =>
      `<li><span class="swatch" style="background:${WARNA[i]}"></span>${esc(n)}<span class="rentang">${rentang[i]}</span></li>`).join("");
    $("#faktorUtama").innerHTML = (MODEL.faktor_utama || []).map((f) =>
      `<li>${esc(label(f.fitur))} <span class="b">(${fmt(f.bobot, 2)})</span></li>`).join("");
    $("#footerInfo").textContent = `Model dibuat ${MODEL.dibuat.slice(0, 10)} · batas wilayah ${WIL.sumber}. `
      + "Potensi banjir adalah skor relatif karena sampel non-banjir pada data latih dibuat otomatis.";
  }

  // ------------------------------------------------------------------ //
  // Kontrol
  // ------------------------------------------------------------------ //
  function setStatus(teks, galat) {
    const s = $("#status");
    s.textContent = teks;
    s.classList.toggle("galat", !!galat);
  }

  async function muatCuaca(paksa) {
    const tombol = $("#muatUlang");
    tombol.disabled = true;
    try {
      state.cuaca = await ambilCuaca(paksa);
      hitungSemua();
    } catch (err) {
      setStatus(`Gagal mengambil data cuaca (${err.message}). Periksa koneksi atau gunakan mode “Simulasi hujan”.`, true);
    } finally {
      tombol.disabled = false;
    }
  }

  function pasangKontrol() {
    document.querySelectorAll('input[name="mode"]').forEach((r) => r.addEventListener("change", () => {
      state.mode = r.value;
      $("#opsiTerkini").hidden = state.mode !== "terkini";
      $("#opsiSimulasi").hidden = state.mode !== "simulasi";
      if (state.mode === "terkini" && !state.cuaca) muatCuaca(false);
      else hitungSemua();
    }));
    $("#waktu").addEventListener("change", (e) => { state.offsetJam = parseInt(e.target.value, 10) || 0; hitungSemua(); });
    $("#muatUlang").addEventListener("click", () => muatCuaca(true));
    let timer;
    ["#hujan1", "#hujan24", "#hujan72"].forEach((id) => $(id).addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(hitungSemua, 250);
    }));
    $("#tampilSemua").addEventListener("click", () => { state.tampilSemua = !state.tampilSemua; isiTabel(); });

    const menu = $("#menuBtn"), ul = $("#menuNav");
    menu.addEventListener("click", () => {
      const buka = ul.classList.toggle("buka");
      menu.setAttribute("aria-expanded", String(buka));
    });
    ul.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => {
      ul.classList.remove("buka");
      menu.setAttribute("aria-expanded", "false");
    }));
  }

  // ------------------------------------------------------------------ //
  function mulai() {
    pasangKontrol();
    if (!MODEL || !WIL || !MN || !window.L) {
      tampilkanGalatData();
      return;
    }
    bangunIndeks();
    isiInfoModel();
    siapkanPeta();
    pasangPencarian();
    muatCuaca(false);
  }

  // dipakai oleh halaman uji (tes_web)
  window.SiagaBanjir = { cari: (q) => (indeksCari.length ? cari(q) : []), state, deretSimulasi, normal };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mulai);
  else mulai();
})();
