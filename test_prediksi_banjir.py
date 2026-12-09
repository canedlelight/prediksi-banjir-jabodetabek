#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test untuk prediksi_banjir_jabodetabek.py

Letakkan file ini satu folder dengan prediksi_banjir_jabodetabek.py.

Jalankan (lokal / Colab):
    python -m unittest -v test_prediksi_banjir        # test offline (cepat, tanpa internet)
    RUN_LIVE=1 python -m unittest -v test_prediksi_banjir   # + test ke API sungguhan

Di Colab:
    !python -m unittest -v test_prediksi_banjir
    import os; os.environ["RUN_LIVE"] = "1"   # lalu jalankan ulang untuk test live

Test offline memakai mock untuk semua API, sehingga tidak memakai kuota dan tidak butuh internet.
"""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

try:
    import xgboost  # noqa: F401
    HAS_XGB = True
except ImportError:                      # supaya modul tetap bisa di-import tanpa xgboost
    sys.modules["xgboost"] = types.SimpleNamespace(XGBRegressor=object)
    HAS_XGB = False

import prediksi_banjir_jabodetabek as m

WAYS = [
    {"kind": "sungai", "coords": [[-6.20, 106.80], [-6.21, 106.81]]},
    {"kind": "kanal", "coords": [[-6.25, 106.85], [-6.25, 106.86]]},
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
class TestKategori(unittest.TestCase):
    def test_ambang(self):
        cases = {0: "Aman / tidak banjir", 4.9: "Aman / tidak banjir", 5: "Rendah (genangan)",
                 29.9: "Rendah (genangan)", 30: "Sedang", 69.9: "Sedang",
                 70: "Tinggi", 149.9: "Tinggi", 150: "Sangat tinggi", 400: "Sangat tinggi"}
        for depth, expected in cases.items():
            self.assertEqual(m.kategori(depth), expected, f"depth={depth}")


class TestWaterwayIndex(unittest.TestCase):
    def test_jarak_dekat_dan_jauh(self):
        ww = m.WaterwayIndex(WAYS)
        d = ww.distances(np.array([-6.205, -6.26]), np.array([106.805, 106.855]))
        self.assertLess(d["sungai"][0], 50)          # titik 1 tepat di atas sungai
        self.assertGreater(d["kanal"][0], 1000)
        self.assertLess(d["kanal"][1], 1500)         # titik 2 dekat kanal (≈1,1 km)
        self.assertTrue(np.allclose(d["min"], np.minimum(d["sungai"], d["kanal"])))

    def test_tanpa_data_kanal(self):
        ww = m.WaterwayIndex([WAYS[0]])
        d = ww.distances(np.array([-6.2]), np.array([106.8]))
        self.assertEqual(d["kanal"][0], 20000.0)     # nilai default bila tidak ada kanal


class TestFiturCuaca(unittest.TestCase):
    def test_akumulasi_hujan(self):
        idx = pd.date_range("2020-01-01", periods=100, freq="h")
        df = pd.DataFrame({"precipitation": 1.0, "relative_humidity_2m": 80.0,
                           "surface_pressure": 1010.0}, index=idx)
        f = m.add_weather_features(df, [])
        self.assertEqual(f["rain_sum_3h"].iloc[50], 3.0)
        self.assertEqual(f["rain_sum_24h"].iloc[50], 24.0)
        self.assertEqual(f["rain_sum_72h"].iloc[99], 72.0)
        self.assertEqual(f["rain_max_6h"].iloc[50], 1.0)
        self.assertEqual(f["pressure_chg_24h"].iloc[50], 0.0)

    def test_variabel_opsional(self):
        idx = pd.date_range("2020-01-01", periods=100, freq="h")
        df = pd.DataFrame({"precipitation": 0.0, "relative_humidity_2m": 80.0,
                           "surface_pressure": 1010.0, "runoff": 0.5,
                           "soil_moisture_0_to_7cm": 0.3}, index=idx)
        f = m.add_weather_features(df, ["runoff", "soil_moisture_0_to_7cm"])
        self.assertAlmostEqual(f["runoff_sum_24h"].iloc[60], 12.0)             # sum
        self.assertAlmostEqual(f["soil_moisture_0_to_7cm_mean_24h"].iloc[60], 0.3)  # mean

    def test_merge_ranges(self):
        hours = pd.to_datetime(["2020-01-10 05:00", "2020-01-11 08:00", "2020-03-01 01:00"])
        r = m.merge_ranges(hours, lookback=4, gap=3)
        self.assertEqual(len(r), 2)
        self.assertEqual(r[0], (pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-11")))
        self.assertEqual(r[1][1], pd.Timestamp("2020-03-01"))


class TestNegatif(unittest.TestCase):
    def test_negatif_valid(self):
        rng = np.random.default_rng(0)
        times = pd.date_range("2021-06-01", periods=40, freq="19h")
        pos = pd.DataFrame({"time_utc": times, "lat": -6.2 + rng.random(40) * 0.3,
                            "lon": 106.7 + rng.random(40) * 0.3, "flood_depth_cm": 30.0})
        neg = m.make_negatives(pos, 1.0, np.random.default_rng(1))
        self.assertGreater(len(neg), 0)
        self.assertTrue((neg["flood_depth_cm"] == 0).all())
        t0, t1 = pd.Timestamp(m.START_DATE), pd.Timestamp(m.END_DATE)
        self.assertTrue(neg["time_utc"].between(t0, t1).all())
        for _, r in neg.iterrows():                   # tidak ada banjir di sekitar (±2 km, ±48 jam)
            near = ((pos["time_utc"] - r["time_utc"]).abs() < pd.Timedelta(hours=48)) \
                & ((pos["lat"] - r["lat"]).abs() < 0.02) & ((pos["lon"] - r["lon"]).abs() < 0.02)
            self.assertFalse(near.any())


# --------------------------------------------------------------------------- #
class TestPetaBencana(BaseCase):
    def test_parsing_dan_filter(self):
        def feat(lon, lat, rd, dtype="flood"):
            return {"geometry": {"coordinates": [lon, lat]},
                    "properties": {"created_at": "2020-01-05T10:00:00.000Z",
                                   "disaster_type": dtype, "report_data": rd}}
        geo = {"result": {"features": [
            feat(106.85, -6.20, {"flood_depth": 40}),                 # valid
            feat(106.86, -6.21, '{"flood_depth": 120}'),              # report_data berupa string JSON
            feat(106.87, -6.22, {}),                                  # tanpa kedalaman -> dibuang
            feat(106.88, -7.50, {"flood_depth": 50}),                 # di luar Jabodetabek -> dibuang
            feat(106.89, -6.23, {"flood_depth": 50}, "earthquake"),   # bukan banjir -> dibuang
        ]}}
        with mock.patch.object(m, "cached_http", return_value=geo):
            df = m.fetch_petabencana("2020-01-01", "2020-01-10")
        self.assertEqual(sorted(df["flood_depth_cm"]), [40.0, 120.0])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["time_utc"]))
        self.assertIsNone(df["time_utc"].dt.tz)

    def test_kosong_memicu_error(self):
        with mock.patch.object(m, "cached_http", return_value={"result": {"features": []}}):
            with self.assertRaises(RuntimeError):
                m.fetch_petabencana("2020-01-01", "2020-01-10")


class TestElevasi(BaseCase):
    def test_batch_dan_cache(self):
        n = 250
        lats = np.linspace(-6.7, -6.0, n)
        lons = np.linspace(106.5, 107.2, n)

        def fake_http(url, params=None, **kw):
            k = len(params["latitude"].split(","))
            self.assertLessEqual(k, 100)                       # batas API
            return {"elevation": [float(x) for x in params["latitude"].split(",")]}

        with mock.patch.object(m, "http_json", side_effect=fake_http) as h:
            e1 = m.get_elevations(lats, lons)
            self.assertEqual(h.call_count, 3)                  # 250 titik -> 3 request
            e2 = m.get_elevations(lats, lons)
            self.assertEqual(h.call_count, 3)                  # panggilan kedua dari cache
        np.testing.assert_allclose(e1, e2)
        np.testing.assert_allclose(e1, np.round(lats, 4))


class TestGeoFeatures(BaseCase):
    def test_kolom_dan_nilai(self):
        df = pd.DataFrame({"lat": [-6.205, -6.26], "lon": [106.805, 106.855]})

        def fake_elev(lats, lons):
            n = len(lats) // 5
            return np.concatenate([np.full(n, 10.0), np.full(4 * n, 14.0)])

        with mock.patch.object(m, "get_elevations", side_effect=fake_elev):
            out = m.add_geo_features(df, m.WaterwayIndex(WAYS))
        self.assertTrue((out["elevation_m"] == 10.0).all())
        self.assertTrue(np.allclose(out["elev_rel_500m"], -4.0))
        self.assertTrue(np.allclose(out["elev_diff_min_500m"], -4.0))
        for c in ("dist_sungai_m", "dist_kanal_m", "dist_waterway_min_m"):
            self.assertIn(c, out.columns)
            self.assertTrue((out[c] >= 0).all())


class TestProbe(BaseCase):
    def test_hanya_variabel_valid(self):
        def fake_http(url, params=None, **kw):
            v = params["hourly"]
            if v == "runoff":
                return {"hourly": {v: [0.1, 0.2]}}
            if v == "surface_runoff":
                return {"hourly": {v: [None, None]}}           # ada tapi kosong
            raise m.APIError("HTTP 400: unknown variable")
        with mock.patch.object(m, "http_json", side_effect=fake_http):
            self.assertEqual(m.probe_optional_vars(), ["runoff"])


class TestPrediksiSatuTitik(BaseCase):
    class FakeModel:
        def predict(self, X):
            assert len(X) == 1
            return np.array([42.0])

    def _patches(self):
        bundle = {"model": self.FakeModel(),
                  "features": ["rain_sum_24h", "elevation_m", "dist_sungai_m", "hour_wib"],
                  "opt_vars": []}
        return [mock.patch.object(m.joblib, "load", return_value=bundle),
                mock.patch.object(m, "fetch_waterways", return_value=WAYS),
                mock.patch.object(m, "fetch_weather_range", side_effect=fake_weather),
                mock.patch.object(m, "get_elevations",
                                  side_effect=lambda la, lo: np.full(len(la), 8.0))]

    def test_prediksi_normal(self):
        ps = self._patches()
        for p in ps:
            p.start()
            self.addCleanup(p.stop)
        r = m.predict_flood(-6.2247, 106.8656, "2020-03-01 12:00", model_path="dummy")
        self.assertEqual(r["kedalaman_cm"], 42.0)
        self.assertEqual(r["kategori"], "Sedang")
        self.assertEqual(r["waktu_utc"], "2020-03-01 05:00:00")     # 12:00 WIB = 05:00 UTC
        self.assertEqual(r["fitur"]["rain_sum_24h"], 48.0)
        self.assertEqual(r["fitur"]["elevation_m"], 8.0)
        self.assertEqual(r["fitur"]["hour_wib"], 12)

    def test_waktu_terlalu_baru(self):
        ps = self._patches()
        for p in ps:
            p.start()
            self.addCleanup(p.stop)
        with self.assertRaises(ValueError):
            m.predict_flood(-6.2, 106.8, pd.Timestamp.now(), model_path="dummy")


@unittest.skipUnless(HAS_XGB, "xgboost tidak terpasang")
class TestPelatihanEndToEnd(BaseCase):
    def test_latih_dengan_data_sintetis(self):
        rng = np.random.default_rng(0)
        days = pd.date_range("2020-02-01", periods=8, freq="2D")
        rows = []
        for d in days:
            for _ in range(10):
                rows.append((d + pd.Timedelta(hours=int(rng.integers(0, 24))),
                             -6.35 + rng.random() * 0.3, 106.7 + rng.random() * 0.3,
                             float(rng.integers(10, 100))))
        pos = pd.DataFrame(rows, columns=["time_utc", "lat", "lon", "flood_depth_cm"])
        model_path = Path(self.tmp.name) / "model.joblib"

        with mock.patch.object(m, "fetch_petabencana", return_value=pos), \
             mock.patch.object(m, "probe_optional_vars", return_value=["runoff"]), \
             mock.patch.object(m, "fetch_waterways", return_value=WAYS), \
             mock.patch.object(m, "fetch_weather_range", side_effect=fake_weather), \
             mock.patch.object(m, "get_elevations",
                               side_effect=lambda la, lo: rng.uniform(1, 30, len(la))), \
             mock.patch.object(m, "MODEL_PATH", model_path):
            m.train("2020-01-01", "2020-12-31")
            self.assertTrue(model_path.exists())
            import joblib
            b = joblib.load(model_path)
            self.assertIn("elevation_m", b["features"])
            self.assertIn("runoff_sum_24h", b["features"])
            self.assertNotIn("flood_depth_cm", b["features"])

            r = m.predict_flood(-6.2247, 106.8656, "2020-02-05 08:00", model_path=model_path)
            self.assertGreaterEqual(r["kedalaman_cm"], 0.0)
            self.assertIn("kategori", r)


# --------------------------------------------------------------------------- #
@unittest.skipUnless(os.environ.get("RUN_LIVE") == "1", "set RUN_LIVE=1 untuk test API sungguhan")
class TestLiveAPI(BaseCase):
    def test_elevasi_monas(self):
        e = m.get_elevations(np.array([-6.1754]), np.array([106.8272]))
        self.assertTrue(0 <= e[0] <= 30, f"elevasi tidak masuk akal: {e[0]}")

    def test_cuaca_archive(self):
        df = m.fetch_weather_range(-6.2, 106.8, "2020-01-01", "2020-01-02", m.BASE_VARS)
        self.assertEqual(len(df), 48)
        self.assertGreater(df["precipitation"].sum(), 0)      # 1 Jan 2020: banjir besar Jakarta

    def test_variabel_opsional(self):
        ok = m.probe_optional_vars()
        print("\n[LIVE] variabel opsional tersedia:", ok)
        self.assertIsInstance(ok, list)

    def test_petabencana(self):
        df = m.fetch_petabencana("2020-01-01", "2020-01-05")
        print(f"\n[LIVE] {len(df)} laporan berkedalaman")
        self.assertGreater(len(df), 0)
        self.assertTrue({"time_utc", "lat", "lon", "flood_depth_cm"} <= set(df.columns))


if __name__ == "__main__":
    unittest.main(verbosity=2)
