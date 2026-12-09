#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test mandiri untuk prediksi_banjir_jabodetabek_mnlr.py
(hanya butuh file skrip tersebut, tanpa modul lain)

Letakkan file ini satu folder dengan prediksi_banjir_jabodetabek_mnlr.py.

Jalankan (lokal / Colab):
    python -m unittest -v test_mnlr_mandiri              # test offline (tanpa internet)
    RUN_LIVE=1 python -m unittest -v test_mnlr_mandiri   # + test ke API sungguhan

Di Colab:
    !python -m unittest -v test_mnlr_mandiri
    import os; os.environ["RUN_LIVE"] = "1"   # lalu jalankan ulang untuk test live

Test offline memakai mock untuk semua API, jadi tidak memakai kuota dan tidak butuh internet.
"""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd

import prediksi_banjir_jabodetabek_mnlr as m

WAYS = [
    {"kind": "sungai", "coords": [[-6.20, 106.80], [-6.30, 106.90]]},
    {"kind": "kanal", "coords": [[-6.25, 106.85], [-6.25, 106.95]]},
]


def fake_weather(lat, lon, start, end, variables):
    """Pengganti fetch_weather_range: hujan konstan 2 mm/jam."""
    idx = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    df = pd.DataFrame(index=idx)
    df.index.name = "time"
    df["precipitation"] = 2.0
    df["relative_humidity_2m"] = 85.0
    df["surface_pressure"] = 1008.0
    for v in variables:
        if v not in df.columns:
            df[v] = 1.0
    return df


def onehot_proba(pred, strength=0.9):
    """Probabilitas (n,5) yang puncaknya di kelas `pred`."""
    p = np.full((len(pred), m.N_CLASS), (1 - strength) / (m.N_CLASS - 1))
    p[np.arange(len(pred)), pred] = strength
    return p


class BaseCase(unittest.TestCase):
    """Setiap test memakai folder cache sementara & sleep dinonaktifkan."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for p in (mock.patch.object(m, "CACHE_DIR", Path(self.tmp.name)),
                  mock.patch.object(m.time, "sleep", lambda *_: None)):
            p.start()
            self.addCleanup(p.stop)


# --------------------------------------------------------------------------- #
# Kelas & preprocessing
# --------------------------------------------------------------------------- #
class TestKelas(unittest.TestCase):
    def test_depth_to_class(self):
        cases = {0: 0, 4.9: 0, 5: 1, 29.9: 1, 30: 2, 69.9: 2, 70: 3, 149.9: 3, 150: 4, 400: 4}
        for depth, k in cases.items():
            self.assertEqual(int(m.depth_to_class(depth)), k, f"depth={depth}")

    def test_depth_to_class_vektor(self):
        np.testing.assert_array_equal(m.depth_to_class([0, 10, 40, 100, 200]), [0, 1, 2, 3, 4])

    def test_kategori(self):
        self.assertEqual(m.kategori(0), "Aman / tidak banjir")
        self.assertEqual(m.kategori(45), "Sedang")
        self.assertEqual(m.kategori(500), "Sangat tinggi")

    def test_jumlah_kelas_konsisten(self):
        self.assertEqual(len(m.CLASS_NAMES), m.N_CLASS)
        self.assertEqual(len(m.CLASS_EDGES), m.N_CLASS - 1)
        self.assertEqual(len(m.DEFAULT_CLASS_DEPTH), m.N_CLASS)


class TestPreprocessing(unittest.TestCase):
    def test_is_log_col(self):
        for c in ("rain_sum_24h", "dist_sungai_m", "runoff", "runoff_sum_24h", "sub_surface_runoff_sum_72h"):
            self.assertTrue(m.is_log_col(c), c)
        for c in ("elevation_m", "pressure_hpa", "hour_sin", "elev_rel_500m", "rh_2m"):
            self.assertFalse(m.is_log_col(c), c)

    def test_prep_clip_negatif(self):
        X = pd.DataFrame({"rain_1h": [-1.0, 2.0], "elevation_m": [-5.0, 10.0]})
        out = m.prep(X, ["rain_1h"])
        self.assertEqual(out["rain_1h"].tolist(), [0.0, 2.0])
        self.assertEqual(out["elevation_m"].tolist(), [-5.0, 10.0])     # kolom non-log tidak diubah
        self.assertEqual(X["rain_1h"].iloc[0], -1.0)                    # input asli tidak dimodifikasi

    def test_fitur_waktu_siklik(self):
        # 17:00 UTC = 00:00 WIB ; 05:00 UTC = 12:00 WIB
        df = pd.DataFrame({"time_utc": pd.to_datetime(["2020-01-01 17:00", "2020-07-01 05:00"])})
        out = m.add_time_features(df)
        self.assertAlmostEqual(out["hour_sin"].iloc[0], 0.0, places=6)
        self.assertAlmostEqual(out["hour_cos"].iloc[0], 1.0, places=6)
        self.assertAlmostEqual(out["hour_cos"].iloc[1], -1.0, places=6)
        self.assertTrue(out[["hour_sin", "hour_cos", "month_sin", "month_cos"]].abs().max().max() <= 1.0)


class TestPipeline(unittest.TestCase):
    FEATS = ["rain_sum_24h", "dist_sungai_m", "elevation_m", "hour_cos"]

    def _data(self, n=120, classes=(0, 1, 3)):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"rain_sum_24h": rng.random(n) * 50, "dist_sungai_m": rng.random(n) * 3000,
                          "elevation_m": rng.random(n) * 30, "hour_cos": rng.uniform(-1, 1, n)})
        X.iloc[3, 0] = np.nan                                           # uji imputasi
        return X, rng.choice(classes, n)

    def test_fit_predict_dan_nan(self):
        pipe, log_cols, names = m.build_pipeline(self.FEATS)
        self.assertEqual(sorted(names), sorted(self.FEATS))
        self.assertEqual(sorted(log_cols), ["dist_sungai_m", "rain_sum_24h"])
        X, y = self._data()
        pipe.fit(m.prep(X, log_cols), y)
        p = pipe.predict_proba(m.prep(X, log_cols))
        self.assertEqual(p.shape, (len(X), 3))
        self.assertFalse(np.isnan(p).any())

    def test_proba_full_kelas_hilang(self):
        pipe, log_cols, _ = m.build_pipeline(self.FEATS)
        X, y = self._data(classes=(0, 1, 3))                            # kelas 2 & 4 tidak ada
        pipe.fit(m.prep(X, log_cols), y)
        full = m.proba_full(pipe, m.prep(X, log_cols))
        self.assertEqual(full.shape, (len(X), m.N_CLASS))
        np.testing.assert_allclose(full.sum(axis=1), 1.0, atol=1e-9)
        self.assertTrue((full[:, [2, 4]] == 0).all())


# --------------------------------------------------------------------------- #
# Metrik evaluasi: Log Loss, QWK, MCC
# --------------------------------------------------------------------------- #
class TestMetrik(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(np.arange(m.N_CLASS), 4)                     # 20 sampel, tiap kelas 4

    def test_prediksi_sempurna(self):
        r = m.evaluate_metrics(self.y, onehot_proba(self.y, 0.96), self.y)
        self.assertAlmostEqual(r["qwk"], 1.0)
        self.assertAlmostEqual(r["mcc"], 1.0)
        self.assertLess(r["log_loss"], 0.1)
        self.assertLess(r["log_loss"], r["baseline_log_loss"])

    def test_baseline(self):
        r = m.evaluate_metrics(self.y, onehot_proba(self.y), self.y)
        self.assertAlmostEqual(r["baseline_qwk"], 0.0)
        self.assertAlmostEqual(r["baseline_mcc"], 0.0)
        self.assertAlmostEqual(r["baseline_log_loss"], np.log(m.N_CLASS), places=2)   # prior ~seragam

    def test_qwk_hukum_kesalahan_jauh_lebih_berat(self):
        near, far = self.y.copy(), self.y.copy()
        near[0] = 1        # aktual 0 -> prediksi 1 (meleset 1 kelas)
        far[0] = 4         # aktual 0 -> prediksi 4 (meleset 4 kelas)
        q_near = m.evaluate_metrics(self.y, onehot_proba(near), self.y)["qwk"]
        q_far = m.evaluate_metrics(self.y, onehot_proba(far), self.y)["qwk"]
        self.assertGreater(q_near, q_far)

    def test_log_loss_hukum_salah_yang_yakin(self):
        wrong = (self.y + 1) % m.N_CLASS
        confident = m.evaluate_metrics(self.y, onehot_proba(wrong, 0.99), self.y)["log_loss"]
        unsure = m.evaluate_metrics(self.y, onehot_proba(wrong, 0.30), self.y)["log_loss"]
        self.assertGreater(confident, unsure)

    def test_prediksi_acak_mendekati_nol(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, m.N_CLASS, 4000)
        pred = rng.integers(0, m.N_CLASS, 4000)
        r = m.evaluate_metrics(y, onehot_proba(pred), y)
        self.assertLess(abs(r["mcc"]), 0.05)
        self.assertLess(abs(r["qwk"]), 0.1)

    def test_kelas_hilang_di_data_uji_tidak_error(self):
        y_test = np.array([0, 0, 1, 1, 2, 2])                           # kelas 3 & 4 tidak ada
        r = m.evaluate_metrics(y_test, onehot_proba(y_test), self.y)
        for k in ("log_loss", "qwk", "mcc"):
            self.assertTrue(np.isfinite(r[k]), k)


# --------------------------------------------------------------------------- #
# Fitur & data
# --------------------------------------------------------------------------- #
class TestWaterwayIndex(unittest.TestCase):
    def test_jarak(self):
        ww = m.WaterwayIndex(WAYS)
        d = ww.distances(np.array([-6.25, -6.40]), np.array([106.85, 106.60]))
        self.assertLess(d["sungai"][0], 60)
        self.assertLess(d["kanal"][0], 60)
        self.assertGreater(d["min"][1], 5000)
        self.assertTrue(np.allclose(d["min"], np.minimum(d["sungai"], d["kanal"])))

    def test_tanpa_kanal(self):
        d = m.WaterwayIndex([WAYS[0]]).distances(np.array([-6.2]), np.array([106.8]))
        self.assertEqual(d["kanal"][0], 20000.0)


class TestFiturCuaca(unittest.TestCase):
    def test_akumulasi_hujan(self):
        idx = pd.date_range("2020-01-01", periods=100, freq="h")
        df = pd.DataFrame({"precipitation": 1.0, "relative_humidity_2m": 80.0,
                           "surface_pressure": 1010.0}, index=idx)
        f = m.add_weather_features(df, [])
        self.assertEqual(f["rain_sum_3h"].iloc[50], 3.0)
        self.assertEqual(f["rain_sum_24h"].iloc[50], 24.0)
        self.assertEqual(f["rain_sum_72h"].iloc[99], 72.0)
        self.assertEqual(f["pressure_chg_24h"].iloc[50], 0.0)

    def test_variabel_opsional(self):
        idx = pd.date_range("2020-01-01", periods=100, freq="h")
        df = pd.DataFrame({"precipitation": 0.0, "relative_humidity_2m": 80.0, "surface_pressure": 1010.0,
                           "runoff": 0.5, "soil_moisture_0_to_7cm": 0.3}, index=idx)
        f = m.add_weather_features(df, ["runoff", "soil_moisture_0_to_7cm"])
        self.assertAlmostEqual(f["runoff_sum_24h"].iloc[60], 12.0)
        self.assertAlmostEqual(f["soil_moisture_0_to_7cm_mean_24h"].iloc[60], 0.3)

    def test_merge_ranges(self):
        hours = pd.to_datetime(["2020-01-10 05:00", "2020-01-11 08:00", "2020-03-01 01:00"])
        r = m.merge_ranges(hours, lookback=4, gap=3)
        self.assertEqual(len(r), 2)
        self.assertEqual(r[0], (pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-11")))


class TestNegatif(unittest.TestCase):
    def test_negatif_valid(self):
        rng = np.random.default_rng(0)
        times = pd.date_range("2021-06-01", periods=40, freq="19h")
        pos = pd.DataFrame({"time_utc": times, "lat": -6.2 + rng.random(40) * 0.3,
                            "lon": 106.7 + rng.random(40) * 0.3, "flood_depth_cm": 30.0})
        neg = m.make_negatives(pos, 1.0, np.random.default_rng(1))
        self.assertGreater(len(neg), 0)
        self.assertTrue((neg["flood_depth_cm"] == 0).all())
        np.testing.assert_array_equal(m.depth_to_class(neg["flood_depth_cm"]), 0)
        for _, r in neg.iterrows():
            near = ((pos["time_utc"] - r["time_utc"]).abs() < pd.Timedelta(hours=48)) \
                & ((pos["lat"] - r["lat"]).abs() < 0.02) & ((pos["lon"] - r["lon"]).abs() < 0.02)
            self.assertFalse(near.any())


class TestPetaBencana(BaseCase):
    def test_parsing_dan_filter(self):
        def feat(lon, lat, rd, dtype="flood"):
            return {"geometry": {"coordinates": [lon, lat]},
                    "properties": {"created_at": "2020-01-05T10:00:00.000Z",
                                   "disaster_type": dtype, "report_data": rd}}
        geo = {"result": {"features": [
            feat(106.85, -6.20, {"flood_depth": 40}),
            feat(106.86, -6.21, '{"flood_depth": 120}'),
            feat(106.87, -6.22, {}),
            feat(106.88, -7.50, {"flood_depth": 50}),
            feat(106.89, -6.23, {"flood_depth": 50}, "earthquake"),
        ]}}
        with mock.patch.object(m, "cached_http", return_value=geo):
            df = m.fetch_petabencana("2020-01-01", "2020-01-10")
        self.assertEqual(sorted(df["flood_depth_cm"]), [40.0, 120.0])
        self.assertIsNone(df["time_utc"].dt.tz)

    def test_kosong_memicu_error(self):
        with mock.patch.object(m, "cached_http", return_value={"result": {"features": []}}):
            with self.assertRaises(RuntimeError):
                m.fetch_petabencana("2020-01-01", "2020-01-10")


class TestElevasi(BaseCase):
    def test_batch_dan_cache(self):
        n = 250
        lats, lons = np.linspace(-6.7, -6.0, n), np.linspace(106.5, 107.2, n)

        def fake_http(url, params=None, **kw):
            self.assertLessEqual(len(params["latitude"].split(",")), 100)
            return {"elevation": [float(x) for x in params["latitude"].split(",")]}

        with mock.patch.object(m, "http_json", side_effect=fake_http) as h:
            e1 = m.get_elevations(lats, lons)
            self.assertEqual(h.call_count, 3)
            e2 = m.get_elevations(lats, lons)
            self.assertEqual(h.call_count, 3)                           # dari cache
        np.testing.assert_allclose(e1, e2)


class TestGeoFeatures(BaseCase):
    def test_kolom_dan_nilai(self):
        df = pd.DataFrame({"lat": [-6.205, -6.26], "lon": [106.805, 106.855]})

        def fake_elev(lats, lons):
            n = len(lats) // 5
            return np.concatenate([np.full(n, 10.0), np.full(4 * n, 14.0)])

        with mock.patch.object(m, "get_elevations", side_effect=fake_elev):
            out = m.add_geo_features(df, m.WaterwayIndex(WAYS))
        self.assertTrue(np.allclose(out["elev_rel_500m"], -4.0))
        for c in ("dist_sungai_m", "dist_kanal_m", "dist_waterway_min_m"):
            self.assertIn(c, out.columns)


class TestProbe(BaseCase):
    def test_hanya_variabel_valid(self):
        def fake_http(url, params=None, **kw):
            v = params["hourly"]
            if v == "runoff":
                return {"hourly": {v: [0.1, 0.2]}}
            if v == "surface_runoff":
                return {"hourly": {v: [None, None]}}
            raise m.APIError("HTTP 400: unknown variable")
        with mock.patch.object(m, "http_json", side_effect=fake_http):
            self.assertEqual(m.probe_optional_vars(), ["runoff"])


# --------------------------------------------------------------------------- #
# Prediksi satu titik
# --------------------------------------------------------------------------- #
class TestPrediksiSatuTitik(BaseCase):
    FEATS = ["rain_sum_24h", "dist_sungai_m", "elevation_m", "hour_cos"]

    def _bundle(self):
        pipe, log_cols, _ = m.build_pipeline(self.FEATS)
        rng = np.random.default_rng(0)
        n = 150
        X = pd.DataFrame({"rain_sum_24h": rng.random(n) * 80, "dist_sungai_m": rng.random(n) * 3000,
                          "elevation_m": rng.random(n) * 30, "hour_cos": rng.uniform(-1, 1, n)})
        y = (X["rain_sum_24h"] // 20).astype(int).clip(0, 4).to_numpy()
        pipe.fit(m.prep(X, log_cols), y)
        return {"pipeline": pipe, "features": self.FEATS, "log_cols": log_cols,
                "opt_vars": [], "class_depth": m.DEFAULT_CLASS_DEPTH.copy()}

    def _start_patches(self):
        for p in (mock.patch.object(m.joblib, "load", return_value=self._bundle()),
                  mock.patch.object(m, "fetch_waterways", return_value=WAYS),
                  mock.patch.object(m, "fetch_weather_range", side_effect=fake_weather),
                  mock.patch.object(m, "get_elevations", side_effect=lambda la, lo: np.full(len(la), 8.0))):
            p.start()
            self.addCleanup(p.stop)

    def test_keluaran_lengkap(self):
        self._start_patches()
        r = m.predict_flood(-6.2247, 106.8656, "2020-03-01 12:00", model_path="dummy")
        self.assertEqual(r["waktu_utc"], "2020-03-01 05:00:00")          # 12:00 WIB = 05:00 UTC
        self.assertEqual(set(r["probabilitas"]), set(m.CLASS_NAMES))
        self.assertAlmostEqual(sum(r["probabilitas"].values()), 1.0, places=2)
        self.assertEqual(r["kategori"], m.CLASS_NAMES[r["kelas"]])
        self.assertEqual(r["kelas"], int(np.argmax(list(r["probabilitas"].values()))))
        self.assertAlmostEqual(r["potensi_banjir"], 1 - r["probabilitas"][m.CLASS_NAMES[0]], places=3)
        self.assertGreaterEqual(r["perkiraan_kedalaman_cm"], 0)
        self.assertEqual(r["fitur"]["rain_sum_24h"], 48.0)               # 2 mm/jam x 24 jam
        self.assertEqual(r["fitur"]["elevation_m"], 8.0)
        self.assertAlmostEqual(r["fitur"]["hour_cos"], -1.0, places=3)   # 12:00 WIB

    def test_waktu_terlalu_baru(self):
        self._start_patches()
        with self.assertRaises(ValueError):
            m.predict_flood(-6.2, 106.8, pd.Timestamp.now(), model_path="dummy")


# --------------------------------------------------------------------------- #
# End-to-end (data sintetis, API dipalsukan)
# --------------------------------------------------------------------------- #
class TestPelatihanEndToEnd(BaseCase):
    def test_latih_lalu_prediksi(self):
        rng = np.random.default_rng(0)
        days = pd.date_range("2020-02-01", periods=24, freq="2D")
        rows = []
        for d in days:
            for _ in range(12):
                rows.append((d + pd.Timedelta(hours=int(rng.integers(0, 24))),
                             -6.35 + rng.random() * 0.3, 106.7 + rng.random() * 0.3,
                             float(rng.choice([8, 20, 45, 60, 90, 120, 180]))))
        pos = pd.DataFrame(rows, columns=["time_utc", "lat", "lon", "flood_depth_cm"])
        model_path = Path(self.tmp.name) / "model.joblib"

        buf = io.StringIO()
        with mock.patch.object(m, "fetch_petabencana", return_value=pos), \
             mock.patch.object(m, "probe_optional_vars", return_value=["runoff"]), \
             mock.patch.object(m, "fetch_waterways", return_value=WAYS), \
             mock.patch.object(m, "fetch_weather_range", side_effect=fake_weather), \
             mock.patch.object(m, "get_elevations", side_effect=lambda la, lo: rng.uniform(1, 30, len(la))), \
             mock.patch.object(m, "MODEL_PATH", model_path), \
             contextlib.redirect_stdout(buf):
            m.train("2020-01-01", "2020-12-31")

            out = buf.getvalue()
            for kata in ("Log Loss", "QWK", "MCC", "Confusion matrix"):
                self.assertIn(kata, out)
            for kata in ("MAE", "RMSE"):                                   # metrik lama sudah diganti
                self.assertNotIn(kata, out)

            self.assertTrue(model_path.exists())
            self.assertTrue((Path(self.tmp.name) / "dataset_fitur_mnlr.csv").exists())
            b = joblib.load(model_path)
            self.assertEqual(set(b), {"pipeline", "features", "log_cols", "opt_vars", "class_depth"})
            self.assertIn("elevation_m", b["features"])
            self.assertIn("runoff_sum_24h", b["features"])
            for meta in m.META_COLS:
                self.assertNotIn(meta, b["features"])
            self.assertEqual(len(b["class_depth"]), m.N_CLASS)

            r = m.predict_flood(-6.2247, 106.8656, "2020-02-05 08:00", model_path=model_path)
            self.assertIn(r["kategori"], m.CLASS_NAMES)
            self.assertTrue(0.0 <= r["potensi_banjir"] <= 1.0)


# --------------------------------------------------------------------------- #
# Test API sungguhan (opsional)
# --------------------------------------------------------------------------- #
@unittest.skipUnless(os.environ.get("RUN_LIVE") == "1", "set RUN_LIVE=1 untuk test API sungguhan")
class TestLiveAPI(BaseCase):
    def test_elevasi_monas(self):
        e = m.get_elevations(np.array([-6.1754]), np.array([106.8272]))
        self.assertTrue(0 <= e[0] <= 30, f"elevasi tidak masuk akal: {e[0]}")

    def test_cuaca_archive(self):
        df = m.fetch_weather_range(-6.2, 106.8, "2020-01-01", "2020-01-02", m.BASE_VARS)
        self.assertEqual(len(df), 48)
        self.assertGreater(df["precipitation"].sum(), 0)

    def test_variabel_opsional(self):
        ok = m.probe_optional_vars()
        print("\n[LIVE] variabel opsional tersedia:", ok)
        self.assertIsInstance(ok, list)

    def test_petabencana(self):
        df = m.fetch_petabencana("2020-01-01", "2020-01-05")
        print(f"\n[LIVE] {len(df)} laporan berkedalaman")
        self.assertGreater(len(df), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
