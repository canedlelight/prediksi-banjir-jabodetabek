#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test untuk ekspor_web_mnlr.py dan website/js/mnlr.js

Letakkan file ini satu folder dengan prediksi_banjir_jabodetabek_mnlr.py & ekspor_web_mnlr.py.

Jalankan:
    python -m unittest -v test_ekspor_web_mnlr

Test offline (tanpa internet). Test browser (TestJavaScript) menjalankan website/js/mnlr.js di
Microsoft Edge / Google Chrome headless dan membandingkan hasilnya dengan scikit-learn & pandas;
otomatis dilewati bila browser tidak ditemukan (set BROWSER=/path/ke/browser untuk memilih).
"""
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import ekspor_web_mnlr as e
import prediksi_banjir_jabodetabek_mnlr as m

ROOT = Path(__file__).resolve().parent
MNLR_JS = ROOT / "website" / "js" / "mnlr.js"


def cari_browser():
    kandidat = [os.environ.get("BROWSER"),
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser"),
                shutil.which("microsoft-edge")]
    return next((k for k in kandidat if k and Path(k).exists()), None)


def frame_sintetis(n_hari=60, per_hari=12, seed=0):
    """Dataset fitur sintetis bersinyal (hujan tinggi + elevasi rendah -> lebih dalam)."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2021-01-01", periods=n_hari, freq="3D"):
        hujan_hari = rng.gamma(2.0, 12.0)
        for _ in range(per_hari):
            r24 = hujan_hari * rng.uniform(0.6, 1.4)
            elev = rng.uniform(-2, 30)
            dist = rng.uniform(20, 3000)
            skor = r24 / 18 - elev / 15 - dist / 3000 + rng.normal(0, 0.35)
            depth = float(np.clip((skor + 0.25) * 90, 0, 300))
            t = d + pd.Timedelta(hours=int(rng.integers(0, 24)))
            rows.append({
                "time_utc": t, "lat": -6.2, "lon": 106.8, "flood_depth_cm": depth, "is_flood": int(depth > 0),
                "rain_1h": r24 / 24, "rain_sum_24h": r24, "rain_sum_72h": r24 * 1.8,
                "rh_2m": 70 + r24 / 3 if rng.random() > 0.1 else np.nan,
                "pressure_chg_24h": rng.normal(0, 1.5),
                "soil_moisture_0_to_7cm_mean_24h": rng.uniform(0.2, 0.45),
                "elevation_m": elev, "elev_rel_500m": rng.normal(0, 2),
                "dist_sungai_m": dist, "dist_kanal_m": rng.uniform(20, 3000),
                "runoff_sum_24h": np.nan,                                  # kolom kosong total
                "hour_sin": np.sin(2 * np.pi * t.hour / 24), "month_cos": np.cos(2 * np.pi * t.month / 12),
            })
    df = pd.DataFrame(rows)
    df["kelas"] = m.depth_to_class(df["flood_depth_cm"])
    return df


def latih_bundle(df):
    features = [c for c in df.columns if c not in m.META_COLS]
    pipe, log_cols, _ = m.build_pipeline(features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(m.prep(df[features], log_cols), df["kelas"])
    depth = np.array([df.loc[df["kelas"] == k, "flood_depth_cm"].mean() if (df["kelas"] == k).any()
                      else m.DEFAULT_CLASS_DEPTH[k] for k in range(m.N_CLASS)])
    return {"pipeline": pipe, "features": features, "log_cols": log_cols,
            "opt_vars": ["soil_moisture_0_to_7cm"], "class_depth": depth}


def baca_js(path, nama):
    teks = Path(path).read_text(encoding="utf-8")
    return json.loads(re.search(rf"window\.{nama} = (.*);\s*$", teks, re.S).group(1))


# --------------------------------------------------------------------------- #
class TestParameterModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = frame_sintetis()
        cls.bundle = latih_bundle(cls.df)

    def _cek(self, bundle, X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = m.proba_full(bundle["pipeline"], m.prep(X[bundle["features"]], bundle["log_cols"]))
        ours = e.proba_dari_parameter(e.parameter_pipeline(bundle), X)
        np.testing.assert_allclose(ours, ref, atol=1e-10)

    def test_identik_dengan_sklearn(self):
        self._cek(self.bundle, self.df)

    def test_nan_negatif_dan_kolom_hilang(self):
        X = self.df.head(40).copy()
        X.loc[X.index[::3], "elevation_m"] = np.nan                  # diimputasi median
        X.loc[X.index[::4], "rain_sum_24h"] = -5.0                    # kolom log di-clip ke 0
        X.loc[X.index[::5], "dist_sungai_m"] = np.nan
        self._cek(self.bundle, X)

    def test_kolom_kosong_dibuang(self):
        p = e.parameter_pipeline(self.bundle)
        self.assertNotIn("runoff_sum_24h", p["kolom"])               # seluruhnya NaN saat latih
        self.assertEqual(len(p["kolom"]), len(p["median"]))
        self.assertEqual(np.asarray(p["coef"]).shape, (len(p["kelas"]), len(p["kolom"])))
        self.assertTrue(all(p["log"][p["kolom"].index(c)] for c in p["kolom"] if m.is_log_col(c)))

    def test_kasus_biner(self):
        df = self.df.copy()
        df["kelas"] = (df["kelas"] >= 2).astype(int)
        b = latih_bundle(df)
        p = e.parameter_pipeline(b)
        self.assertEqual(p["kelas"], [0, 1])
        self.assertEqual(len(p["coef"]), 2)
        self._cek(b, df)


class TestEksporModel(unittest.TestCase):
    def test_file_js_lengkap(self):
        df = frame_sintetis()
        bundle = latih_bundle(df)
        with tempfile.TemporaryDirectory() as tmp:
            joblib.dump(bundle, Path(tmp) / "model.joblib")
            df.to_csv(Path(tmp) / "data.csv", index=False)
            e.ekspor_model(Path(tmp) / "model.joblib", Path(tmp) / "data.csv", tmp)
            js = baca_js(Path(tmp) / "model_mnlr.js", "MODEL_MNLR")
        for k in ("kolom", "log", "median", "mean", "scale", "kelas", "coef", "intercept",
                  "nama_kelas", "kedalaman_kelas", "opt_vars", "metrik", "contoh_uji", "faktor_utama"):
            self.assertIn(k, js)
        r = js["metrik"]
        for k in ("log_loss", "qwk", "mcc", "baseline_log_loss", "n_latih", "n_uji", "periode_mulai"):
            self.assertIn(k, r)
        self.assertLess(r["log_loss"], r["baseline_log_loss"])         # data sintetis bersinyal
        self.assertEqual(len(js["contoh_uji"]), min(e.N_CONTOH_UJI, r["n_uji"]))
        self.assertAlmostEqual(sum(js["contoh_uji"][0]["proba"]), 1.0, places=9)

    def test_tanpa_dataset(self):
        bundle = latih_bundle(frame_sintetis(n_hari=10))
        with tempfile.TemporaryDirectory() as tmp:
            joblib.dump(bundle, Path(tmp) / "model.joblib")
            e.ekspor_model(Path(tmp) / "model.joblib", Path(tmp) / "tidak_ada.csv", tmp)
            js = baca_js(Path(tmp) / "model_mnlr.js", "MODEL_MNLR")
        self.assertIsNone(js["metrik"])
        self.assertEqual(js["contoh_uji"], [])


# --------------------------------------------------------------------------- #
KOTAK = {"type": "Polygon", "coordinates": [[[106.80, -6.30], [106.90, -6.30], [106.90, -6.20],
                                              [106.80, -6.20], [106.80, -6.30]]]}
LUBANG = {"type": "Polygon", "coordinates": [[[106.80, -6.30], [106.85, -6.30], [106.85, -6.20],
                                               [106.80, -6.20], [106.80, -6.30]]]}


class TestGeometri(unittest.TestCase):
    def test_di_dalam(self):
        lon, lat = np.array([106.85, 106.95, 106.81]), np.array([-6.25, -6.25, -6.21])
        np.testing.assert_array_equal(e.di_dalam(KOTAK, lon, lat), [True, False, True])
        donat = {"type": "Polygon", "coordinates": KOTAK["coordinates"] + [
            [[106.84, -6.26], [106.86, -6.26], [106.86, -6.24], [106.84, -6.24], [106.84, -6.26]]]}
        np.testing.assert_array_equal(e.di_dalam(donat, lon, lat), [False, False, True])
        multi = {"type": "MultiPolygon", "coordinates": [KOTAK["coordinates"]]}
        self.assertTrue(e.di_dalam(multi, 106.85, -6.25)[0])

    def test_titik_sampel(self):
        t = e.titik_sampel(KOTAK, -6.25, 106.85)
        self.assertEqual(t[0], (-6.25, 106.85))                       # pusat selalu pertama
        self.assertEqual(len(t), e.MAKS_TITIK_PER_KECAMATAN)
        self.assertTrue(all(e.di_dalam(KOTAK, b, a)[0] for a, b in t))
        self.assertEqual(len(set(t)), len(t))

    def test_titik_sisa_menghindari_kecamatan(self):
        t = e.titik_sampel(KOTAK, n_maks=10, n_grid=12, kecuali=[LUBANG])
        self.assertGreater(len(t), 3)
        self.assertTrue(all(b > 106.85 for _, b in t))                # hanya separuh timur

    def test_di_luar_bbox(self):
        laut = {"type": "Polygon", "coordinates": [[[110.0, -5.0], [110.1, -5.0], [110.1, -4.9],
                                                    [110.0, -4.9], [110.0, -5.0]]]}
        self.assertEqual(e.titik_sampel(laut, -4.95, 110.05), [])

    def test_nama_resmi(self):
        self.assertEqual(e.nama_resmi({"official_name": "Kota Administrasi Jakarta Pusat"}), "jakarta pusat")
        self.assertEqual(e.nama_resmi({"official_name": "Kota Tangeran Selatan"}), "kota tangerang selatan")
        self.assertEqual(e.nama_resmi({"name": "Kab Bekasi"}), "kabupaten bekasi")
        semua = {n.lower() for n in e.KOTA_JABODETABEK}
        self.assertIn("kabupaten bogor", semua)


# --------------------------------------------------------------------------- #
BROWSER = cari_browser()


@unittest.skipUnless(BROWSER and MNLR_JS.exists(), "browser Edge/Chrome atau website/js/mnlr.js tidak ditemukan")
class TestJavaScript(unittest.TestCase):
    """mnlr.js harus memberi hasil identik dengan pipeline Python."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        df = frame_sintetis()
        bundle = latih_bundle(df)
        joblib.dump(bundle, tmp / "model.joblib")
        df.to_csv(tmp / "data.csv", index=False)
        e.ekspor_model(tmp / "model.joblib", tmp / "data.csv", tmp)
        cls.model = baca_js(tmp / "model_mnlr.js", "MODEL_MNLR")

        # deret cuaca per jam dengan nilai kosong, lalu fitur referensi dari pandas
        rng = np.random.default_rng(3)
        n = 120
        idx = pd.date_range("2024-01-01", periods=n, freq="h")
        cuaca = pd.DataFrame({
            "precipitation": rng.gamma(0.4, 3.0, n) * (rng.random(n) < 0.4),
            "relative_humidity_2m": rng.uniform(60, 100, n),
            "surface_pressure": rng.normal(1008, 2, n),
            "soil_moisture_0_to_7cm": rng.uniform(0.2, 0.45, n),
        }, index=idx)
        for c, k in (("precipitation", 9), ("relative_humidity_2m", 12), ("surface_pressure", 7),
                     ("soil_moisture_0_to_7cm", 15)):
            cuaca.iloc[rng.choice(n, k, replace=False), cuaca.columns.get_loc(c)] = np.nan
        fitur = m.add_weather_features(cuaca, ["soil_moisture_0_to_7cm"])
        cls.indeks = [0, 3, 10, 30, 77, 119]
        cls.fitur_ref = fitur.iloc[cls.indeks]
        waktu = pd.to_datetime(["2024-01-01 17:00", "2024-07-15 05:00", "2024-12-31 23:00"])
        cls.waktu_ref = m.add_time_features(pd.DataFrame({"time_utc": waktu}))

        uji = {
            "deret": {c: [None if pd.isna(v) else float(v) for v in cuaca[c]] for c in cuaca},
            "indeks": cls.indeks,
            "waktu": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in waktu],
            "contoh": cls.model["contoh_uji"],
        }
        halaman = tmp / "uji.html"
        halaman.write_text(f"""<!DOCTYPE html><html><body><pre id="out">belum</pre>
<script src="{(tmp / 'model_mnlr.js').as_uri()}"></script>
<script src="{MNLR_JS.as_uri()}"></script>
<script>
const U = {json.dumps(uji)};
const bersih = (o) => JSON.parse(JSON.stringify(o, (k, v) => (typeof v === "number" && !isFinite(v)) ? "NaN" : v));
const out = {{
  proba: U.contoh.map((c) => MNLR.prediksi(MODEL_MNLR, c.fitur).proba),
  cuaca: U.indeks.map((i) => bersih(MNLR.fiturCuaca(U.deret, i, MODEL_MNLR.opt_vars))),
  waktu: U.waktu.map((t) => MNLR.fiturWaktu(new Date(t))),
  gabung: MNLR.gabung(MODEL_MNLR, U.contoh.slice(0, 3).map((c) => MNLR.prediksi(MODEL_MNLR, c.fitur))),
}};
document.getElementById("out").textContent = JSON.stringify(out);
</script></body></html>""", encoding="utf-8")
        hasil = subprocess.run(
            [BROWSER, "--headless", "--disable-gpu", "--no-first-run", "--allow-file-access-from-files",
             f"--user-data-dir={tmp / 'profil'}", "--virtual-time-budget=5000", "--dump-dom", halaman.as_uri()],
            capture_output=True, text=True, encoding="utf-8", timeout=120)
        isi = re.search(r'<pre id="out">(.*?)</pre>', hasil.stdout, re.S)
        if not isi or isi.group(1) == "belum":
            raise RuntimeError(f"Browser tidak menjalankan mnlr.js:\n{hasil.stdout[-2000:]}\n{hasil.stderr[-2000:]}")
        cls.out = json.loads(html.unescape(isi.group(1)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_proba_sama_dengan_sklearn(self):
        ref = np.array([c["proba"] for c in self.model["contoh_uji"]])
        np.testing.assert_allclose(np.array(self.out["proba"]), ref, atol=1e-9)

    def test_fitur_cuaca_sama_dengan_pandas(self):
        for baris_js, (_, baris_py) in zip(self.out["cuaca"], self.fitur_ref.iterrows()):
            for c, v in baris_py.items():
                js = baris_js[c]
                if pd.isna(v):
                    self.assertEqual(js, "NaN", c)
                else:
                    self.assertAlmostEqual(js, float(v), places=9, msg=c)

    def test_fitur_waktu(self):
        for js, (_, py) in zip(self.out["waktu"], self.waktu_ref.iterrows()):
            for c in ("hour_sin", "hour_cos", "month_sin", "month_cos"):
                self.assertAlmostEqual(js[c], py[c], places=12, msg=c)

    def test_gabung(self):
        g = self.out["gabung"]
        ref = np.array([c["proba"] for c in self.model["contoh_uji"][:3]]).mean(axis=0)
        np.testing.assert_allclose(g["proba"], ref, atol=1e-9)
        self.assertAlmostEqual(g["potensi"], 1 - ref[0], places=9)
        self.assertEqual(g["kelas"], int(np.argmax(ref)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
