/*
 * mnlr.js — Model MNLR (Multinomial Logistic Regression) banjir Jabodetabek di browser.
 *
 * Mereproduksi persis pipeline scikit-learn dari prediksi_banjir_jabodetabek_mnlr.py:
 *   fitur  -> clip >= 0 (kolom log) -> isi nilai kosong dengan median data latih
 *          -> log1p (kolom log) -> StandardScaler -> softmax(koefisien · z + intercept)
 * Parameter diekspor oleh ekspor_web_mnlr.py ke data/model_mnlr.js (window.MODEL_MNLR).
 *
 * Perhitungan fitur cuaca meniru add_weather_features() (rolling window per jam, ujung
 * jendela = jam target, min_periods = 1).
 */
(function (global) {
  "use strict";

  const AGREGASI_OPSIONAL = {
    runoff: "sum", surface_runoff: "sum", sub_surface_runoff: "sum", soil_moisture_0_to_7cm: "mean",
  };

  const angka = (v) => typeof v === "number" && Number.isFinite(v);
  const nilai = (v) => (angka(v) ? v : NaN);

  function jendela(arr, idx, h) {
    return arr.slice(Math.max(0, idx - h + 1), idx + 1);
  }
  function jumlah(xs) {                       // rolling(...).sum(): abaikan NaN, NaN bila kosong
    let s = 0, n = 0;
    for (const x of xs) if (angka(x)) { s += x; n++; }
    return n ? s : NaN;
  }
  function rataRata(xs) {
    const s = jumlah(xs);
    const n = xs.filter(angka).length;
    return n ? s / n : NaN;
  }
  function maksimum(xs) {
    const v = xs.filter(angka);
    return v.length ? Math.max(...v) : NaN;
  }

  /**
   * Fitur cuaca pada jam ke-idx dari deret per jam.
   * @param {Object} h  {precipitation: [], relative_humidity_2m: [], surface_pressure: [], ...}
   * @param {number} idx indeks jam target
   * @param {string[]} optVars variabel opsional yang dipakai model (mis. soil_moisture_0_to_7cm)
   */
  function fiturCuaca(h, idx, optVars) {
    const p = (h.precipitation || []).map((v) => (angka(v) ? v : 0));   // hujan kosong -> 0
    const f = {};
    f.rain_1h = p[idx];
    for (const n of [3, 6, 12, 24, 48, 72]) f[`rain_sum_${n}h`] = jumlah(jendela(p, idx, n));
    f.rain_max_6h = maksimum(jendela(p, idx, 6));
    f.rain_max_24h = maksimum(jendela(p, idx, 24));

    const rh = h.relative_humidity_2m || [];
    f.rh_2m = nilai(rh[idx]);
    f.rh_mean_24h = rataRata(jendela(rh, idx, 24));

    const ps = h.surface_pressure || [];
    f.pressure_hpa = nilai(ps[idx]);
    f.pressure_chg_6h = idx >= 6 ? nilai(ps[idx]) - nilai(ps[idx - 6]) : NaN;
    f.pressure_chg_24h = idx >= 24 ? nilai(ps[idx]) - nilai(ps[idx - 24]) : NaN;

    for (const v of optVars || []) {
      const s = h[v] || [];
      const agg = AGREGASI_OPSIONAL[v] || "mean";
      f[v] = nilai(s[idx]);
      for (const n of [24, 72]) {
        const w = jendela(s, idx, n);
        f[`${v}_${agg}_${n}h`] = agg === "sum" ? jumlah(w) : rataRata(w);
      }
    }
    return f;
  }

  /** Fitur waktu siklik dari waktu UTC (jam & bulan dihitung dalam WIB = UTC+7). */
  function fiturWaktu(tanggalUtc) {
    const wib = new Date(tanggalUtc.getTime() + 7 * 3600 * 1000);
    const jam = wib.getUTCHours();
    const bulan = wib.getUTCMonth() + 1;
    return {
      hour_sin: Math.sin((2 * Math.PI * jam) / 24),
      hour_cos: Math.cos((2 * Math.PI * jam) / 24),
      month_sin: Math.sin((2 * Math.PI * (bulan - 1)) / 12),
      month_cos: Math.cos((2 * Math.PI * (bulan - 1)) / 12),
    };
  }

  /**
   * Prediksi MNLR untuk satu set fitur.
   * @returns {{proba:number[], kelas:number, potensi:number, kedalaman:number,
   *            diimputasi:string[], z:number[]}}
   */
  function prediksi(model, fitur) {
    const diimputasi = [];
    const z = model.kolom.map((c, j) => {
      let x = fitur[c];
      if (!angka(x)) {
        x = model.median[j];
        diimputasi.push(c);
      } else if (model.log[j]) {
        x = Math.max(x, 0);
      }
      if (model.log[j]) x = Math.log1p(x);
      return (x - model.mean[j]) / model.scale[j];
    });
    const logit = model.coef.map((w, k) => w.reduce((s, wj, j) => s + wj * z[j], model.intercept[k]));
    const maks = Math.max(...logit);
    const e = logit.map((v) => Math.exp(v - maks));
    const total = e.reduce((a, b) => a + b, 0);
    const proba = new Array(model.nama_kelas.length).fill(0);
    model.kelas.forEach((k, i) => { proba[k] = e[i] / total; });
    return ringkas(model, proba, { diimputasi, z });
  }

  function ringkas(model, proba, extra) {
    const kelas = proba.indexOf(Math.max(...proba));
    const kedalaman = proba.reduce((s, p, k) => s + p * model.kedalaman_kelas[k], 0);
    return Object.assign({ proba, kelas, potensi: 1 - proba[0], kedalaman }, extra || {});
  }

  /** Gabungkan prediksi beberapa titik sampel menjadi risiko satu wilayah (rata-rata peluang). */
  function gabung(model, daftar) {
    const n = daftar.length;
    const proba = new Array(model.nama_kelas.length).fill(0);
    daftar.forEach((d) => d.proba.forEach((p, k) => { proba[k] += p / n; }));
    const terparah = daftar.reduce((a, b) => (b.potensi > a.potensi ? b : a), daftar[0]);
    return ringkas(model, proba, { n_titik: n, potensi_maks: terparah.potensi });
  }

  /**
   * Kontribusi tiap fitur terhadap log-odds kelas `target` dibanding kelas Aman (0):
   *   log(P(target)/P(Aman)) = Σ_j (w_target,j − w_aman,j) · z_j + konstanta
   * Positif = mendorong ke arah banjir, negatif = ke arah aman.
   */
  function kontribusi(model, z, target) {
    const iT = model.kelas.indexOf(target);
    const i0 = model.kelas.indexOf(0);
    if (iT < 0 || i0 < 0 || iT === i0) return [];
    return model.kolom
      .map((c, j) => ({ fitur: c, nilai: (model.coef[iT][j] - model.coef[i0][j]) * z[j] }))
      .sort((a, b) => Math.abs(b.nilai) - Math.abs(a.nilai));
  }

  const api = { fiturCuaca, fiturWaktu, prediksi, gabung, kontribusi };
  global.MNLR = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
