import contextlib
import html
import io
import joblib
import json
import math
import numpy as np
import os
import pandas as pd
import re
import shutil
import subprocess
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import model as m
import periksa_akurasi as pa


WAYS = [
    {"kind": "sungai", "coords": [[-6.20, 106.80], [-6.30, 106.90]]},
    {"kind": "kanal", "coords": [[-6.25, 106.85], [-6.25, 106.95]]},
]


SMALL_FEATURES = ["rain_sum_24h", "elevation_m", "dist_sungai_m", "hour_sin", "hour_cos"]


def fake_weather(lat, lon, start, end, variables):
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


def synthetic_frame(n_days=70, per_day=16, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-01-01", periods=n_days, freq="3D")
    rows = []
    for d in days:
        day_rain = rng.gamma(2.0, 12.0)
        for _ in range(per_day):
            rain24 = day_rain * rng.uniform(0.6, 1.4)
            elev = rng.uniform(1, 30)
            dist = rng.uniform(20, 3000)
            score = rain24 / 18 - elev / 15 - dist / 3000 + rng.normal(0, 0.35)
            depth = float(np.clip((score + 0.25) * 90, 0, 300))
            t = d + pd.Timedelta(hours=int(rng.integers(0, 24)))
            wib_h = (t + pd.Timedelta(hours=7)).hour
            rows.append({
                "time_utc": t, "lat": -6.3 + rng.random() * 0.3, "lon": 106.7 + rng.random() * 0.3,
                "flood_depth_cm": depth, "is_flood": int(depth > 0),
                "rain_1h": rain24 / 24, "rain_sum_24h": rain24, "rain_sum_72h": rain24 * 1.8,
                "elevation_m": elev, "elev_rel_500m": elev - rng.uniform(1, 30),
                "dist_sungai_m": dist, "dist_kanal_m": rng.uniform(20, 3000),
                "rh_2m": 70 + rain24 / 3, "pressure_hpa": 1010 - rain24 / 10,
                "hour_sin": np.sin(2 * np.pi * wib_h / 24), "hour_cos": np.cos(2 * np.pi * wib_h / 24),
            })
    df = pd.DataFrame(rows)
    df["kelas"] = m.depth_to_class(df["flood_depth_cm"])
    return df


class BaseCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for p in (mock.patch.object(m, "CACHE_DIR", Path(self.tmp.name)),
                  mock.patch.object(m.time, "sleep", lambda *_: None)):
            p.start()
            self.addCleanup(p.stop)


class TestKelasInti(unittest.TestCase):
    def test_batas_kelas(self):
        cases = {0: 0, 4.99: 0, 5: 1, 29.9: 1, 30: 2, 69.9: 2, 70: 3, 149.9: 3, 150: 4, 400: 4}
        for depth, k in cases.items():
            self.assertEqual(int(m.depth_to_class(depth)), k, f"depth={depth}")
            self.assertEqual(m.kategori(depth), m.CLASS_NAMES[k])

    def test_vektor(self):
        np.testing.assert_array_equal(m.depth_to_class([0, 10, 50, 100, 200]), [0, 1, 2, 3, 4])


class TestMetrikInti(unittest.TestCase):
    def test_prediksi_sempurna(self):
        y = np.array([0, 0, 1, 2, 3, 4, 0, 1])
        P = np.eye(5)[y] * 0.96 + 0.008
        r = m.evaluate_metrics(y, P, y)
        self.assertLess(r["log_loss"], 0.05)
        self.assertAlmostEqual(r["qwk"], 1.0, places=6)
        self.assertAlmostEqual(r["mcc"], 1.0, places=6)

    def test_baseline_konstan_nol(self):
        y = np.array([0, 0, 1, 2, 3, 4, 0, 1])
        r = m.evaluate_metrics(y, np.eye(5)[y], y)
        self.assertAlmostEqual(r["baseline_qwk"], 0.0, places=6)
        self.assertAlmostEqual(r["baseline_mcc"], 0.0, places=6)

    def test_log_loss_seragam(self):
        y = np.array([0, 1, 2, 3, 4])
        r = m.evaluate_metrics(y, np.full((5, 5), 0.2), y)
        self.assertAlmostEqual(r["log_loss"], np.log(5), places=6)

    def test_mcc_nilai_tangan(self):
        y = np.array([0, 0, 1, 1])
        P = np.eye(5)[[0, 1, 1, 1]]
        self.assertAlmostEqual(m.evaluate_metrics(y, P, y)["mcc"], 2 / np.sqrt(12), places=4)

    def test_qwk_menghukum_selisih_besar(self):
        y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
        near = np.clip(y + 1, 0, 4)
        far = np.where(y >= 2, 0, 4)
        q_near = m.evaluate_metrics(y, np.eye(5)[near], y)["qwk"]
        q_far = m.evaluate_metrics(y, np.eye(5)[far], y)["qwk"]
        self.assertGreater(q_near, q_far)

    def test_log_loss_menghukum_yakin_tapi_salah(self):
        y = np.array([0, 0, 1, 2])
        yakin_salah = np.tile([0.02, 0.02, 0.01, 0.01, 0.94], (4, 1))
        ragu = np.tile([0.3, 0.3, 0.2, 0.1, 0.1], (4, 1))
        self.assertGreater(m.evaluate_metrics(y, yakin_salah, y)["log_loss"],
                           m.evaluate_metrics(y, ragu, y)["log_loss"])


class TestMetrikBiner(unittest.TestCase):
    """Skor banjir/tidak banjir (1 - P(Aman)) yang dipakai sebagai keluaran utama website."""

    def test_sempurna(self):
        y = np.array([0, 0, 1, 2, 3, 4])
        r = m.evaluate_metrics(y, np.eye(5)[y] * 0.96 + 0.008, y)
        self.assertAlmostEqual(r["roc_auc"], 1.0, places=6)
        self.assertAlmostEqual(r["pr_auc"], 1.0, places=6)
        self.assertLess(r["brier_biner"], 0.01)

    def test_tebakan_konstan_auc_setengah(self):
        y = np.array([0, 0, 1, 2, 3, 4])
        r = m.evaluate_metrics(y, np.full((6, 5), 0.2), y)
        self.assertAlmostEqual(r["roc_auc"], 0.5, places=6)

    def test_memakai_satu_dikurangi_peluang_aman(self):
        # p_biner = [0,2 ; 0,7] melawan y_biner = [0 ; 1] -> Brier = (0,04 + 0,09) / 2
        y = np.array([0, 1])
        proba = np.array([[0.8, 0.2, 0.0, 0.0, 0.0], [0.3, 0.7, 0.0, 0.0, 0.0]])
        r = m.evaluate_metrics(y, proba, np.array([0, 1, 2, 3, 4]))
        self.assertAlmostEqual(r["brier_biner"], 0.065, places=9)
        self.assertAlmostEqual(r["roc_auc"], 1.0, places=9)

    def test_kelas_kedalaman_tidak_mengubah_skor_biner(self):
        # Memindahkan massa peluang antar kelas banjir tidak boleh menggeser skor biner:
        # inilah alasan kelas kedalaman diturunkan jadi keterangan tambahan di website.
        y = np.array([0, 1, 2, 3])
        a = np.array([[0.9, 0.1, 0.0, 0.0, 0.0], [0.2, 0.8, 0.0, 0.0, 0.0],
                      [0.3, 0.0, 0.7, 0.0, 0.0], [0.1, 0.0, 0.0, 0.9, 0.0]])
        b = a.copy()
        b[:, 1:] = a[:, 1:][:, ::-1]          # acak ulang kelas banjir, P(Aman) tetap
        ra, rb = m.evaluate_metrics(y, a, y), m.evaluate_metrics(y, b, y)
        for k in ("roc_auc", "pr_auc", "brier_biner", "prevalensi_banjir"):
            self.assertAlmostEqual(ra[k], rb[k], places=12, msg=k)

    def test_prevalensi(self):
        y = np.array([0, 0, 1, 2])
        self.assertAlmostEqual(m.evaluate_metrics(y, np.full((4, 5), 0.2), y)["prevalensi_banjir"], 0.5)

    def test_satu_kelas_saja_tidak_error(self):
        y = np.zeros(5, dtype=int)
        r = m.evaluate_metrics(y, np.full((5, 5), 0.2), np.array([0, 1, 2, 3, 4]))
        self.assertNotIn("roc_auc", r)        # ROC-AUC tak terdefinisi, bukan nilai palsu
        self.assertNotIn("pr_auc", r)
        self.assertTrue(np.isfinite(r["brier_biner"]))


class TestFitur(unittest.TestCase):
    def test_waterway(self):
        d = m.WaterwayIndex(WAYS).distances(np.array([-6.20]), np.array([106.80]))
        self.assertLess(d["sungai"][0], 50)
        self.assertTrue(np.allclose(d["min"], np.minimum(d["sungai"], d["kanal"])))

    def test_akumulasi_hujan(self):
        idx = pd.date_range("2020-01-01", periods=100, freq="h")
        df = pd.DataFrame({"precipitation": 1.0, "relative_humidity_2m": 80.0,
                           "surface_pressure": 1010.0}, index=idx)
        f = m.add_weather_features(df, [])
        self.assertEqual(f["rain_sum_24h"].iloc[50], 24.0)
        self.assertEqual(f["rain_sum_72h"].iloc[99], 72.0)

    def test_fitur_waktu_siklik(self):
        df = pd.DataFrame({"time_utc": pd.to_datetime(["2020-01-01 23:00", "2020-07-01 05:00"])})
        out = m.add_time_features(df)
        self.assertAlmostEqual(out["hour_sin"].iloc[0], 1.0, places=6)
        self.assertAlmostEqual(out["hour_cos"].iloc[1], -1.0, places=6)
        for c in ("hour_sin", "hour_cos", "month_sin", "month_cos"):
            self.assertTrue(out[c].between(-1, 1).all())

    def test_is_log_col_dan_prep(self):
        self.assertTrue(m.is_log_col("rain_sum_24h"))
        self.assertTrue(m.is_log_col("dist_sungai_m"))
        self.assertTrue(m.is_log_col("sub_surface_runoff_sum_24h"))
        self.assertFalse(m.is_log_col("elevation_m"))
        X = pd.DataFrame({"rain_1h": [-1.0, 2.0], "elevation_m": [-3.0, 4.0]})
        out = m.prep(X, ["rain_1h"])
        self.assertEqual(out["rain_1h"].tolist(), [0.0, 2.0])
        self.assertEqual(out["elevation_m"].tolist(), [-3.0, 4.0])


class TestPipelineInti(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic_frame()
        cls.feats = pa.feature_columns(cls.df)

    def test_kolom_fitur_tidak_memuat_target(self):
        for bad in ("kelas", "flood_depth_cm", "time_utc", "lat", "lon", "is_flood"):
            self.assertNotIn(bad, self.feats)

    def test_fit_proba_dengan_nan(self):
        df = self.df.copy()
        df.loc[df.index[::7], "rh_2m"] = np.nan
        pipe, log_cols, names = m.build_pipeline(self.feats)
        pipe.fit(m.prep(df[self.feats], log_cols), df["kelas"])
        P = m.proba_full(pipe, m.prep(df[self.feats], log_cols))
        self.assertEqual(P.shape, (len(df), m.N_CLASS))
        np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-6)
        self.assertFalse(np.isnan(P).any())
        self.assertEqual(len(names), len(self.feats))

    def test_kelas_hilang_probabilitas_nol(self):
        df = self.df[self.df["kelas"] < 3]
        pipe, log_cols, _ = m.build_pipeline(self.feats)
        pipe.fit(m.prep(df[self.feats], log_cols), df["kelas"])
        P = m.proba_full(pipe, m.prep(df[self.feats], log_cols))
        self.assertTrue((P[:, 3:] == 0).all())
        np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-6)

    def test_model_mengalahkan_baseline_pada_data_bersinyal(self):
        tr, te = pa.split_group(self.df)
        res, _, _ = pa.score(self.df.iloc[tr], self.df.iloc[te], self.feats)
        self.assertLess(res["log_loss"], res["baseline_log_loss"])
        self.assertGreater(res["qwk"], 0.3)
        self.assertGreater(res["mcc"], 0.15)


class TestPrediksiSatuTitikInti(BaseCase):
    def setUp(self):
        super().setUp()
        df = synthetic_frame()
        pipe, log_cols, _ = m.build_pipeline(SMALL_FEATURES)
        pipe.fit(m.prep(df[SMALL_FEATURES], log_cols), df["kelas"])
        self.bundle = {"pipeline": pipe, "features": SMALL_FEATURES, "log_cols": log_cols,
                       "opt_vars": [], "class_depth": m.DEFAULT_CLASS_DEPTH.copy()}
        for p in (mock.patch.object(m.joblib, "load", return_value=self.bundle),
                  mock.patch.object(m, "fetch_waterways", return_value=WAYS),
                  mock.patch.object(m, "fetch_weather_range", side_effect=fake_weather),
                  mock.patch.object(m, "get_elevations", side_effect=lambda la, lo: np.full(len(la), 8.0))):
            p.start()
            self.addCleanup(p.stop)

    def test_prediksi_normal(self):
        r = m.predict_flood(-6.2247, 106.8656, "2020-03-01 12:00", model_path="dummy")
        self.assertEqual(r["waktu_utc"], "2020-03-01 05:00:00")
        self.assertIn(r["kategori"], m.CLASS_NAMES)
        self.assertEqual(m.CLASS_NAMES[r["kelas"]], r["kategori"])
        self.assertAlmostEqual(sum(r["probabilitas"].values()), 1.0, places=2)
        self.assertAlmostEqual(r["potensi_banjir"], 1 - r["probabilitas"][m.CLASS_NAMES[0]], places=3)
        self.assertGreaterEqual(r["perkiraan_kedalaman_cm"], 0)
        self.assertEqual(r["fitur"]["rain_sum_24h"], 48.0)
        self.assertEqual(r["fitur"]["elevation_m"], 8.0)

    def test_hujan_lebat_menaikkan_potensi(self):
        lebat = lambda *a: fake_weather(*a).assign(precipitation=12.0)
        with mock.patch.object(m, "fetch_weather_range", side_effect=lebat):
            r_lebat = m.predict_flood(-6.2247, 106.8656, "2020-03-01 12:00", model_path="dummy")
        r_biasa = m.predict_flood(-6.2247, 106.8656, "2020-03-01 12:00", model_path="dummy")
        self.assertGreaterEqual(r_lebat["potensi_banjir"], r_biasa["potensi_banjir"])

    def test_waktu_terlalu_baru(self):
        with self.assertRaises(ValueError):
            m.predict_flood(-6.2, 106.8, pd.Timestamp.now(), model_path="dummy")


class TestPelatihanEndToEndInti(BaseCase):
    def test_latih_cetak_metrik_dan_simpan_model(self):
        rng = np.random.default_rng(0)
        days = pd.date_range("2020-02-01", periods=30, freq="2D")
        rows = [(d + pd.Timedelta(hours=int(rng.integers(0, 24))), -6.35 + rng.random() * 0.3,
                 106.7 + rng.random() * 0.3, float(rng.choice([8, 20, 45, 60, 90, 120, 180])))
                for d in days for _ in range(12)]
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
            import joblib
            b = joblib.load(model_path)
            r = m.predict_flood(-6.2247, 106.8656, "2020-02-05 08:00", model_path=model_path)
        out = buf.getvalue()
        for kata in ("Log Loss", "QWK", "MCC", "Confusion matrix"):
            self.assertIn(kata, out)
        self.assertNotIn("MAE", out)

        self.assertEqual(set(b), {"pipeline", "features", "log_cols", "opt_vars", "class_depth"})
        self.assertIn("runoff_sum_24h", b["features"])
        self.assertNotIn("kelas", b["features"])
        self.assertIn(r["kategori"], m.CLASS_NAMES)


class TestPeriksaAkurasi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic_frame()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cls.R = pa.run_checks(cls.df, kfold=5)
        cls.report = buf.getvalue()

    def test_semua_bagian_ada(self):
        for key in ("A_split_acak_per_hari", "B_kfold_per_hari", "C_split_kronologis",
                    "D_biner_banjir_vs_aman", "E_kalibrasi", "F_label_diacak"):
            self.assertIn(key, self.R)
            self.assertTrue(self.R[key], key)
        for kata in ("Log Loss", "QWK", "MCC", "KALIBRASI", "UJI LABEL DIACAK", "CATATAN OTOMATIS"):
            self.assertIn(kata, self.report)

    def test_model_mengalahkan_baseline_di_semua_skema(self):
        for key in ("A_split_acak_per_hari", "C_split_kronologis"):
            r = self.R[key]
            self.assertLess(r["log_loss"], r["baseline_log_loss"], key)
            self.assertGreater(r["qwk"], 0.25, key)
        B = self.R["B_kfold_per_hari"]
        self.assertLess(B["log_loss_mean"], B["baseline_log_loss_mean"])
        self.assertGreater(B["qwk_mean"], 0.25)

    def test_label_diacak_mendekati_nol(self):
        F = self.R["F_label_diacak"]
        self.assertLess(F["qwk_max_abs"], 0.25)
        self.assertLess(F["mcc_max_abs"], 0.25)

    def test_split_kronologis_tanpa_tumpang_tindih(self):
        tr, te = pa.split_temporal(self.df)
        t_tr, t_te = self.df.iloc[tr]["time_utc"], self.df.iloc[te]["time_utc"]
        self.assertGreater(t_te.min() - t_tr.max(), pd.Timedelta(days=pa.GAP_DAYS) - pd.Timedelta(days=1))
        self.assertEqual(len(set(tr) & set(te)), 0)

    def test_split_acak_tidak_membocorkan_hari(self):
        tr, te = pa.split_group(self.df)
        d_tr = set(self.df.iloc[tr]["time_utc"].dt.date)
        d_te = set(self.df.iloc[te]["time_utc"].dt.date)
        self.assertEqual(d_tr & d_te, set())

    def test_biner_dan_kalibrasi_valid(self):
        D, E = self.R["D_biner_banjir_vs_aman"], self.R["E_kalibrasi"]
        self.assertGreater(D["roc_auc"], 0.7)
        recalls = [r["recall"] for r in D["ambang"] if pd.notna(r["recall"])]
        self.assertEqual(recalls, sorted(recalls, reverse=True))
        self.assertTrue(0 <= E["brier"] <= 1 and 0 <= E["ece"] <= 1)
        self.assertEqual(sum(b["n"] for b in E["bins"]), self.R["A_split_acak_per_hari"]["n_test"])

    def test_deteksi_kebocoran_label_acak(self):
        df = self.df.copy()
        df["bocor"] = df["kelas"] * 10.0 + 5.0
        feats = pa.feature_columns(df)
        tr, te = pa.split_group(df)
        res, _, _ = pa.score(df.iloc[tr], df.iloc[te], feats)
        self.assertGreater(res["qwk"], 0.9)


class TestLiveAPIInti(BaseCase):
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


def onehot_proba(pred, strength=0.9):
    p = np.full((len(pred), m.N_CLASS), (1 - strength) / (m.N_CLASS - 1))
    p[np.arange(len(pred)), pred] = strength
    return p


class TestKelasMandiri(unittest.TestCase):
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
        self.assertEqual(out["elevation_m"].tolist(), [-5.0, 10.0])
        self.assertEqual(X["rain_1h"].iloc[0], -1.0)

    def test_fitur_waktu_siklik(self):
        df = pd.DataFrame({"time_utc": pd.to_datetime(["2020-01-01 17:00", "2020-07-01 05:00"])})
        out = m.add_time_features(df)
        self.assertAlmostEqual(out["hour_sin"].iloc[0], 0.0, places=6)
        self.assertAlmostEqual(out["hour_cos"].iloc[0], 1.0, places=6)
        self.assertAlmostEqual(out["hour_cos"].iloc[1], -1.0, places=6)
        self.assertTrue(out[["hour_sin", "hour_cos", "month_sin", "month_cos"]].abs().max().max() <= 1.0)


class TestPipelineMandiri(unittest.TestCase):
    FEATS = ["rain_sum_24h", "dist_sungai_m", "elevation_m", "hour_cos"]

    def _data(self, n=120, classes=(0, 1, 3)):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"rain_sum_24h": rng.random(n) * 50, "dist_sungai_m": rng.random(n) * 3000,
                          "elevation_m": rng.random(n) * 30, "hour_cos": rng.uniform(-1, 1, n)})
        X.iloc[3, 0] = np.nan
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
        X, y = self._data(classes=(0, 1, 3))
        pipe.fit(m.prep(X, log_cols), y)
        full = m.proba_full(pipe, m.prep(X, log_cols))
        self.assertEqual(full.shape, (len(X), m.N_CLASS))
        np.testing.assert_allclose(full.sum(axis=1), 1.0, atol=1e-9)
        self.assertTrue((full[:, [2, 4]] == 0).all())


class TestMetrikMandiri(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(np.arange(m.N_CLASS), 4)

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
        self.assertAlmostEqual(r["baseline_log_loss"], np.log(m.N_CLASS), places=2)

    def test_qwk_hukum_kesalahan_jauh_lebih_berat(self):
        near, far = self.y.copy(), self.y.copy()
        near[0] = 1
        far[0] = 4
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
        y_test = np.array([0, 0, 1, 1, 2, 2])
        r = m.evaluate_metrics(y_test, onehot_proba(y_test), self.y)
        for k in ("log_loss", "qwk", "mcc"):
            self.assertTrue(np.isfinite(r[k]), k)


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
            self.assertEqual(h.call_count, 3)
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


class TestPrediksiSatuTitikMandiri(BaseCase):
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
        self.assertEqual(r["waktu_utc"], "2020-03-01 05:00:00")
        self.assertEqual(set(r["probabilitas"]), set(m.CLASS_NAMES))
        self.assertAlmostEqual(sum(r["probabilitas"].values()), 1.0, places=2)
        self.assertEqual(r["kategori"], m.CLASS_NAMES[r["kelas"]])
        self.assertEqual(r["kelas"], int(np.argmax(list(r["probabilitas"].values()))))
        self.assertAlmostEqual(r["potensi_banjir"], 1 - r["probabilitas"][m.CLASS_NAMES[0]], places=3)
        self.assertGreaterEqual(r["perkiraan_kedalaman_cm"], 0)
        self.assertEqual(r["fitur"]["rain_sum_24h"], 48.0)
        self.assertEqual(r["fitur"]["elevation_m"], 8.0)
        self.assertAlmostEqual(r["fitur"]["hour_cos"], -1.0, places=3)

    def test_waktu_terlalu_baru(self):
        self._start_patches()
        with self.assertRaises(ValueError):
            m.predict_flood(-6.2, 106.8, pd.Timestamp.now(), model_path="dummy")


class TestPelatihanEndToEndMandiri(BaseCase):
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
            for kata in ("MAE", "RMSE"):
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


class TestLiveAPIMandiri(BaseCase):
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


ROOT = Path(__file__).resolve().parent.parent


MNLR_JS = ROOT / "frontend" / "js" / "mnlr.js"


def cari_browser():
    kandidat = [os.environ.get("BROWSER"),
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser"),
                shutil.which("microsoft-edge")]
    return next((k for k in kandidat if k and Path(k).exists()), None)


def frame_sintetis(n_hari=60, per_hari=12, seed=0):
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
                "runoff_sum_24h": np.nan,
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


class TestParameterModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = frame_sintetis()
        cls.bundle = latih_bundle(cls.df)

    def _cek(self, bundle, X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = m.proba_full(bundle["pipeline"], m.prep(X[bundle["features"]], bundle["log_cols"]))
        ours = m.proba_dari_parameter(m.parameter_pipeline(bundle), X)
        np.testing.assert_allclose(ours, ref, atol=1e-10)

    def test_identik_dengan_sklearn(self):
        self._cek(self.bundle, self.df)

    def test_nan_negatif_dan_kolom_hilang(self):
        X = self.df.head(40).copy()
        X.loc[X.index[::3], "elevation_m"] = np.nan
        X.loc[X.index[::4], "rain_sum_24h"] = -5.0
        X.loc[X.index[::5], "dist_sungai_m"] = np.nan
        self._cek(self.bundle, X)

    def test_kolom_kosong_dibuang(self):
        p = m.parameter_pipeline(self.bundle)
        self.assertNotIn("runoff_sum_24h", p["kolom"])
        self.assertEqual(len(p["kolom"]), len(p["median"]))
        self.assertEqual(np.asarray(p["coef"]).shape, (len(p["kelas"]), len(p["kolom"])))
        self.assertTrue(all(p["log"][p["kolom"].index(c)] for c in p["kolom"] if m.is_log_col(c)))

    def test_kasus_biner(self):
        df = self.df.copy()
        df["kelas"] = (df["kelas"] >= 2).astype(int)
        b = latih_bundle(df)
        p = m.parameter_pipeline(b)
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
            m.ekspor_model(Path(tmp) / "model.joblib", Path(tmp) / "data.csv", tmp)
            js = baca_js(Path(tmp) / "model_mnlr.js", "MODEL_MNLR")
        for k in ("kolom", "log", "median", "mean", "scale", "kelas", "coef", "intercept",
                  "nama_kelas", "kedalaman_kelas", "opt_vars", "metrik", "contoh_uji", "faktor_utama"):
            self.assertIn(k, js)
        r = js["metrik"]
        for k in ("log_loss", "qwk", "mcc", "baseline_log_loss", "n_latih", "n_uji", "periode_mulai"):
            self.assertIn(k, r)
        self.assertLess(r["log_loss"], r["baseline_log_loss"])
        self.assertEqual(len(js["contoh_uji"]), min(m.N_CONTOH_UJI, r["n_uji"]))
        self.assertAlmostEqual(sum(js["contoh_uji"][0]["proba"]), 1.0, places=9)

    def test_tanpa_dataset(self):
        bundle = latih_bundle(frame_sintetis(n_hari=10))
        with tempfile.TemporaryDirectory() as tmp:
            joblib.dump(bundle, Path(tmp) / "model.joblib")
            m.ekspor_model(Path(tmp) / "model.joblib", Path(tmp) / "tidak_ada.csv", tmp)
            js = baca_js(Path(tmp) / "model_mnlr.js", "MODEL_MNLR")
        self.assertIsNone(js["metrik"])
        self.assertEqual(js["contoh_uji"], [])


KOTAK = {"type": "Polygon", "coordinates": [[[106.80, -6.30], [106.90, -6.30], [106.90, -6.20],
                                              [106.80, -6.20], [106.80, -6.30]]]}


LUBANG = {"type": "Polygon", "coordinates": [[[106.80, -6.30], [106.85, -6.30], [106.85, -6.20],
                                               [106.80, -6.20], [106.80, -6.30]]]}


class TestGeometri(unittest.TestCase):
    def test_di_dalam(self):
        lon, lat = np.array([106.85, 106.95, 106.81]), np.array([-6.25, -6.25, -6.21])
        np.testing.assert_array_equal(m.di_dalam(KOTAK, lon, lat), [True, False, True])
        donat = {"type": "Polygon", "coordinates": KOTAK["coordinates"] + [
            [[106.84, -6.26], [106.86, -6.26], [106.86, -6.24], [106.84, -6.24], [106.84, -6.26]]]}
        np.testing.assert_array_equal(m.di_dalam(donat, lon, lat), [False, False, True])
        multi = {"type": "MultiPolygon", "coordinates": [KOTAK["coordinates"]]}
        self.assertTrue(m.di_dalam(multi, 106.85, -6.25)[0])

    def test_titik_sampel(self):
        t = m.titik_sampel(KOTAK, -6.25, 106.85)
        self.assertEqual(t[0], (-6.25, 106.85))
        self.assertEqual(len(t), m.MAKS_TITIK_PER_KECAMATAN)
        self.assertTrue(all(m.di_dalam(KOTAK, b, a)[0] for a, b in t))
        self.assertEqual(len(set(t)), len(t))

    def test_titik_sisa_menghindari_kecamatan(self):
        t = m.titik_sampel(KOTAK, n_maks=10, n_grid=12, kecuali=[LUBANG])
        self.assertGreater(len(t), 3)
        self.assertTrue(all(b > 106.85 for _, b in t))

    def test_di_luar_bbox(self):
        laut = {"type": "Polygon", "coordinates": [[[110.0, -5.0], [110.1, -5.0], [110.1, -4.9],
                                                    [110.0, -4.9], [110.0, -5.0]]]}
        self.assertEqual(m.titik_sampel(laut, -4.95, 110.05), [])

    def test_nama_resmi(self):
        self.assertEqual(m.nama_resmi({"official_name": "Kota Administrasi Jakarta Pusat"}), "jakarta pusat")
        self.assertEqual(m.nama_resmi({"official_name": "Kota Tangeran Selatan"}), "kota tangerang selatan")
        self.assertEqual(m.nama_resmi({"name": "Kab Bekasi"}), "kabupaten bekasi")
        semua = {n.lower() for n in m.KOTA_JABODETABEK}
        self.assertIn("kabupaten bogor", semua)

    def test_batas_lokal_terbaca(self):
        hasil = m.batas_lokal()
        for kota, n in (("Kabupaten Bekasi", 23), ("Kota Bekasi", 12)):
            if kota not in hasil:
                continue
            daftar = hasil[kota]
            self.assertEqual(len(daftar), n, kota)
            for nama, kode, g in daftar:
                self.assertIn(g["type"], ("Polygon", "MultiPolygon"))
                self.assertTrue(g["coordinates"])
                self.assertTrue(kode)
            self.assertEqual(len({k for _, k, _ in daftar}), n, kota)

    def test_batas_lokal_terdaftar_lengkap(self):
        for kota, src in m.BATAS_LOKAL.items():
            self.assertIn(kota, m.KOTA_JABODETABEK)
            if not src.ganti:
                # Sumber penambal: kecamatannya belum ada di OSM, jadi harus
                # terdaftar di ALIAS_KECAMATAN agar bisa dicari & masuk blok sisa.
                self.assertIn(kota, m.ALIAS_KECAMATAN, kota)
            if src.kunci_kota:
                self.assertTrue(src.nilai_kota, kota)

    def test_sumber_batas_bawaan(self):
        src = m.SumberBatas("x.geojson", "nama", "kode")
        self.assertIsNone(src.kunci_kota)
        self.assertIsNone(src.nilai_kota)
        self.assertFalse(src.ganti)

    def test_batas_lokal_dki_lengkap(self):
        hasil = m.batas_lokal()
        harap = {"Jakarta Pusat": 8, "Jakarta Utara": 6, "Jakarta Barat": 8,
                 "Jakarta Selatan": 10, "Jakarta Timur": 10}
        if not any(k in hasil for k in harap):
            self.skipTest("batas_kecamatan_dki.geojson tidak ada di cache")
        for kota, n in harap.items():
            self.assertIn(kota, hasil)
            self.assertEqual(len(hasil[kota]), n, kota)
            # kdcpum 6 digit: 31=DKI, dua digit berikutnya kode kota
            for _, kode, _ in hasil[kota]:
                self.assertRegex(kode, r"^31\d{4}$")
        semua = [k for kota in harap for _, k, _ in hasil[kota]]
        self.assertEqual(len(set(semua)), 42)

    def test_batas_lokal_satu_berkas_disaring_per_kota(self):
        """Satu berkas DKI dipakai 5 kota; tiap kota hanya boleh dapat miliknya."""
        hasil = m.batas_lokal()
        if "Jakarta Barat" not in hasil:
            self.skipTest("batas_kecamatan_dki.geojson tidak ada di cache")
        pusat = {n for n, _, _ in hasil["Jakarta Pusat"]}
        barat = {n for n, _, _ in hasil["Jakarta Barat"]}
        self.assertIn("Menteng", pusat)
        self.assertIn("Kalideres", barat)
        self.assertEqual(pusat & barat, set())

    def test_batas_lokal_ejaan_dki_mengikuti_proyek(self):
        hasil = m.batas_lokal()
        if "Jakarta Barat" not in hasil:
            self.skipTest("batas_kecamatan_dki.geojson tidak ada di cache")
        barat = {n for n, _, _ in hasil["Jakarta Barat"]}
        selatan = {n for n, _, _ in hasil["Jakarta Selatan"]}
        self.assertIn("Kalideres", barat)        # sumber menulis "KALI DERES"
        self.assertNotIn("Kali Deres", barat)
        self.assertIn("Setiabudi", selatan)      # sumber menulis "SETIA BUDI"
        self.assertNotIn("Setia Budi", selatan)

    def test_batas_dki_lebih_rinci_daripada_osm(self):
        """Alasan penggantian: poligon resmi harus jauh lebih rinci, bukan sekadar beda."""
        hasil = m.batas_lokal()
        if "Jakarta Pusat" not in hasil:
            self.skipTest("batas_kecamatan_dki.geojson tidak ada di cache")
        def simpul(g):
            c = g["coordinates"]
            return (sum(len(r) for r in c) if g["type"] == "Polygon"
                    else sum(len(r) for p in c for r in p))
        total = sum(simpul(g) for kota in hasil if kota.startswith("Jakarta")
                    for _, _, g in hasil[kota])
        self.assertGreater(total, 6000)          # OSM hanya ~2.157 simpul untuk 42 kecamatan

    def test_sederhanakan_geom_menjaga_cincin(self):
        sudut = [2 * math.pi * i / 400 for i in range(400)]
        ring = [[106.8 + 0.01 * math.cos(a), -6.2 + 0.01 * math.sin(a)] for a in sudut]
        ring.append(ring[0])
        geom = {"type": "Polygon", "coordinates": [ring]}
        hasil = m.sederhanakan_geom(geom, 0.00005)
        baru = hasil["coordinates"][0]
        self.assertLess(len(baru), len(ring) // 4)
        self.assertGreaterEqual(len(baru), 4)
        self.assertEqual(baru[0], baru[-1])

    def test_sederhanakan_geom_cincin_degenerat_utuh(self):
        ring = [[106.8 + 0.00001 * i, -6.2 + 0.000004 * i] for i in range(400)]
        ring.append(ring[0])
        geom = {"type": "Polygon", "coordinates": [ring]}
        hasil = m.sederhanakan_geom(geom, 0.00005)
        self.assertEqual(hasil["coordinates"][0], ring)

    def test_sederhanakan_geom_tanpa_toleransi_utuh(self):
        geom = {"type": "Polygon",
                "coordinates": [[[0, 0], [0, 1], [1, 1], [1, 0], [0, 0]]]}
        self.assertEqual(m.sederhanakan_geom(geom, 0), geom)

    def test_sederhanakan_geom_segitiga_tetap_sah(self):
        geom = {"type": "Polygon",
                "coordinates": [[[0, 0], [0, 1], [1, 0], [0, 0]]]}
        hasil = m.sederhanakan_geom(geom, 10.0)
        r = hasil["coordinates"][0]
        self.assertGreaterEqual(len(r), 4)
        self.assertEqual(r[0], r[-1])

    def test_sederhanakan_geom_multipolygon(self):
        kotak = [[0, 0], [0, 1], [1, 1], [1, 0], [0, 0]]
        geom = {"type": "MultiPolygon", "coordinates": [[kotak], [kotak]]}
        hasil = m.sederhanakan_geom(geom, 0.00005)
        self.assertEqual(hasil["type"], "MultiPolygon")
        self.assertEqual(len(hasil["coordinates"]), 2)
        for poly in hasil["coordinates"]:
            for r in poly:
                self.assertEqual(r[0], r[-1])

    def test_batas_lokal_memakai_ejaan_proyek(self):
        hasil = m.batas_lokal()
        if "Kabupaten Bekasi" not in hasil:
            self.skipTest("berkas batas pelengkap tidak ada di cache")
        for kota in ("Kabupaten Bekasi", "Kota Bekasi"):
            if kota not in hasil:
                continue
            nama = {n for n, _, _ in hasil[kota]}
            self.assertEqual(nama, set(m.ALIAS_KECAMATAN[kota]), kota)
        bekab = {n for n, _, _ in hasil.get("Kabupaten Bekasi", [])}
        if bekab:
            self.assertIn("Muaragembong", bekab)
            self.assertNotIn("Muara Gembong", bekab)
        bekot = {n for n, _, _ in hasil.get("Kota Bekasi", [])}
        if bekot:
            self.assertIn("Medan Satria", bekot)
            self.assertNotIn("Medansatria", bekot)


BROWSER = cari_browser()


class TestJavaScript(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        df = frame_sintetis()
        bundle = latih_bundle(df)
        joblib.dump(bundle, tmp / "model.joblib")
        df.to_csv(tmp / "data.csv", index=False)
        m.ekspor_model(tmp / "model.joblib", tmp / "data.csv", tmp)
        cls.model = baca_js(tmp / "model_mnlr.js", "MODEL_MNLR")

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
