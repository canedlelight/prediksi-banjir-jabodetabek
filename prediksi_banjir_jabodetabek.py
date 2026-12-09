#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prediksi potensi / kedalaman banjir Jabodetabek dengan XGBoost
==============================================================

Sumber data
-----------
* Laporan historis banjir : PetaBencana.id  (target = flood_depth dalam cm)
* Cuaca per jam           : Open-Meteo Archive API (curah hujan, kelembapan relatif,
                            tekanan permukaan, runoff / sub-surface runoff bila tersedia)
* Elevasi tanah (mdpl)    : Open-Meteo Elevation API
* Jarak ke sungai/kanal   : OpenStreetMap via Overpass API (fitur waterway)

Instalasi:
    pip install requests pandas numpy scipy scikit-learn xgboost joblib

Pemakaian:
    python prediksi_banjir_jabodetabek.py latih
    python prediksi_banjir_jabodetabek.py latih --mulai 2020-01-01 --akhir 2024-12-31
    python prediksi_banjir_jabodetabek.py prediksi --lat -6.2247 --lon 106.8656 --waktu "2020-01-01 06:00"

Catatan: waktu input untuk prediksi dianggap WIB (Asia/Jakarta) bila tanpa zona waktu.
Semua respons API di-cache di folder ./cache_banjir sehingga run berikutnya jauh lebih cepat.
"""

import argparse
import hashlib
import json
import logging
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

# --------------------------------------------------------------------------- #
# KONFIGURASI
# --------------------------------------------------------------------------- #
BBOX = (-6.75, 106.40, -5.95, 107.25)      # (selatan, barat, utara, timur) Jabodetabek
START_DATE = "2020-01-01"
END_DATE = "2024-12-31"

CACHE_DIR = Path("cache_banjir")
MODEL_PATH = Path("model_banjir_jabodetabek.joblib")
CACHE_DIR.mkdir(exist_ok=True)

PETABENCANA_URL = "https://data.petabencana.id/reports/archive"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

# Variabel wajib & opsional Open-Meteo. Variabel opsional (runoff dll.) diuji dulu
# (probe) karena ketersediaannya bisa berbeda; yang tidak tersedia otomatis dilewati.
BASE_VARS = ["precipitation", "relative_humidity_2m", "surface_pressure"]
OPTIONAL_VARS = {                    # nama variabel -> cara agregasi 24/72 jam
    "runoff": "sum",
    "surface_runoff": "sum",
    "sub_surface_runoff": "sum",
    "soil_moisture_0_to_7cm": "mean",
}

GRID_DEG = 0.1          # resolusi grid cuaca (≈ resolusi ERA5-Land) untuk menghemat request
LOOKBACK_DAYS = 4       # data cuaca sebelum kejadian (untuk akumulasi 72 jam)
NEG_RATIO = 1.0         # rasio sampel "tidak banjir" (kedalaman 0) terhadap laporan banjir
MAX_DEPTH_CM = 500      # buang outlier kedalaman
SEED = 42

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("banjir")


# --------------------------------------------------------------------------- #
# UTILITAS HTTP + CACHE
# --------------------------------------------------------------------------- #
class APIError(Exception):
    pass


def http_json(url, params=None, method="GET", data=None, retries=6, timeout=180):
    """HTTP dengan retry + exponential backoff (429/5xx)."""
    last = None
    for i in range(retries):
        try:
            r = requests.request(
                method, url, params=params, data=data, timeout=timeout,
                headers={"User-Agent": "flood-ml-jabodetabek/1.0"},
            )
        except requests.RequestException as e:
            last = e
            time.sleep(min(60, 2 ** i))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            last = APIError(f"HTTP {r.status_code}")
            time.sleep(min(90, 5 * 2 ** i))
            continue
        raise APIError(f"HTTP {r.status_code}: {r.text[:200]}")
    raise APIError(f"Gagal mengakses {url}: {last}")


def cached_http(prefix, url, params=None, method="GET", data=None):
    key = hashlib.md5(json.dumps([url, params, data], sort_keys=True, default=str).encode()).hexdigest()
    path = CACHE_DIR / f"{prefix}_{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    js = http_json(url, params=params, method=method, data=data)
    path.write_text(json.dumps(js))
    return js


# --------------------------------------------------------------------------- #
# 1) LAPORAN BANJIR - PetaBencana
# --------------------------------------------------------------------------- #
def fetch_petabencana(start, end):
    """Ambil arsip laporan banjir (per 30 hari) dan kembalikan DataFrame
    [time_utc, lat, lon, flood_depth_cm] hanya untuk laporan yang punya kedalaman."""
    cache = CACHE_DIR / f"petabencana_{start}_{end}.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["time_utc"])

    s_, w_, n_, e_ = BBOX
    rows = []
    cur, last = pd.Timestamp(start), pd.Timestamp(end)
    while cur <= last:
        nxt = min(cur + pd.Timedelta(days=29), last)
        params = {
            "start": cur.strftime("%Y-%m-%dT00:00:00+0000"),
            "end": (nxt + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00+0000"),
            "geoformat": "geojson",
        }
        try:
            js = cached_http("pb", PETABENCANA_URL, params)
            feats = (js.get("result") or js).get("features", [])
        except APIError as e:
            log.warning("PetaBencana %s..%s gagal: %s", params["start"], params["end"], e)
            feats = []
        for f in feats:
            try:
                props = f.get("properties", {})
                lon, lat = f["geometry"]["coordinates"][:2]
                if props.get("disaster_type") not in (None, "flood"):
                    continue
                if not (s_ <= lat <= n_ and w_ <= lon <= e_):
                    continue
                rd = props.get("report_data") or {}
                if isinstance(rd, str):
                    rd = json.loads(rd)
                depth = rd.get("flood_depth")
                if depth is None:
                    continue
                rows.append((props.get("created_at"), lat, lon, float(depth)))
            except (KeyError, ValueError, TypeError, json.JSONDecodeError):
                continue
        log.info("PetaBencana %s s/d %s -> total %d laporan berkedalaman", cur.date(), nxt.date(), len(rows))
        cur = nxt + pd.Timedelta(days=1)
        time.sleep(0.3)

    df = pd.DataFrame(rows, columns=["time_utc", "lat", "lon", "flood_depth_cm"])
    if df.empty:
        raise RuntimeError("Tidak ada laporan banjir berkedalaman yang berhasil diambil dari PetaBencana.")
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True).dt.tz_localize(None)
    df = df[(df["flood_depth_cm"] > 0) & (df["flood_depth_cm"] <= MAX_DEPTH_CM)]
    df = df.drop_duplicates().reset_index(drop=True)
    df.to_csv(cache, index=False)
    return df


def make_negatives(pos, ratio, rng):
    """Sampel 'tidak banjir' (kedalaman 0): lokasi sama dengan laporan banjir tetapi
    waktunya digeser 5-20 hari, dan tidak ada laporan banjir di sekitarnya (±2 km, ±48 jam)."""
    n_target = int(len(pos) * ratio)
    if n_target == 0:
        return pos.iloc[0:0].copy()
    t = pos["time_utc"].to_numpy("datetime64[s]").astype("int64")
    la, lo = pos["lat"].to_numpy(), pos["lon"].to_numpy()
    t_min, t_max = pd.Timestamp(START_DATE), pd.Timestamp(END_DATE)
    out, tries = [], 0
    while len(out) < n_target and tries < n_target * 20:
        tries += 1
        i = rng.integers(len(pos))
        shift = int(rng.choice([-1, 1]) * rng.integers(5, 21) * 86400 + rng.integers(0, 86400))
        tt = t[i] + shift
        ts = pd.Timestamp(tt, unit="s")
        if not (t_min <= ts <= t_max):
            continue
        near = (np.abs(t - tt) < 48 * 3600) & (np.abs(la - la[i]) < 0.02) & (np.abs(lo - lo[i]) < 0.02)
        if near.any():
            continue
        out.append((ts, la[i], lo[i], 0.0))
    return pd.DataFrame(out, columns=["time_utc", "lat", "lon", "flood_depth_cm"])


# --------------------------------------------------------------------------- #
# 2) CUACA PER JAM - Open-Meteo Archive
# --------------------------------------------------------------------------- #
def probe_optional_vars():
    """Cek variabel opsional (runoff, dll.) mana yang benar-benar tersedia di Archive API."""
    path = CACHE_DIR / "optional_vars.json"
    if path.exists():
        return json.loads(path.read_text())
    ok = []
    for v in OPTIONAL_VARS:
        try:
            js = http_json(ARCHIVE_URL, params={
                "latitude": -6.2, "longitude": 106.8, "start_date": "2023-01-01",
                "end_date": "2023-01-02", "hourly": v, "timezone": "GMT"})
            vals = js.get("hourly", {}).get(v)
            if vals and any(x is not None for x in vals):
                ok.append(v)
        except APIError as e:
            log.info("Variabel '%s' tidak tersedia (%s)", v, str(e)[:80])
        time.sleep(0.3)
    log.info("Variabel opsional tersedia: %s", ok or "tidak ada")
    path.write_text(json.dumps(ok))
    return ok


def fetch_weather_range(lat, lon, start, end, variables):
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "hourly": ",".join(variables), "timezone": "GMT"}
    js = cached_http("wx", ARCHIVE_URL, params)
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time").asfreq("h")


def add_weather_features(df, opt_vars):
    """Turunkan fitur akumulasi/intensitas dari data per jam."""
    p = df["precipitation"].fillna(0.0)
    out = pd.DataFrame(index=df.index)
    out["rain_1h"] = p
    for h in (3, 6, 12, 24, 48, 72):
        out[f"rain_sum_{h}h"] = p.rolling(h, min_periods=1).sum()
    out["rain_max_6h"] = p.rolling(6, min_periods=1).max()
    out["rain_max_24h"] = p.rolling(24, min_periods=1).max()
    rh = df["relative_humidity_2m"]
    out["rh_2m"] = rh
    out["rh_mean_24h"] = rh.rolling(24, min_periods=1).mean()
    ps = df["surface_pressure"]
    out["pressure_hpa"] = ps
    out["pressure_chg_6h"] = ps.diff(6)
    out["pressure_chg_24h"] = ps.diff(24)
    for v in opt_vars:
        s = df[v]
        out[v] = s
        agg = OPTIONAL_VARS[v]
        for h in (24, 72):
            r = s.rolling(h, min_periods=1)
            out[f"{v}_{agg}_{h}h"] = r.sum() if agg == "sum" else r.mean()
    return out


def merge_ranges(hours, lookback=LOOKBACK_DAYS, gap=3):
    """Gabungkan kebutuhan tanggal menjadi rentang kontinu agar request lebih sedikit."""
    days = pd.Series(pd.to_datetime(hours)).dt.floor("D").drop_duplicates().sort_values()
    merged = []
    for d in days:
        s, e = d - pd.Timedelta(days=lookback), d
        if merged and s <= merged[-1][1] + pd.Timedelta(days=gap):
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def weather_features_for_cell(clat, clon, hours, opt_vars):
    frames = []
    for s, e in merge_ranges(hours):
        df = fetch_weather_range(clat, clon, s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d"),
                                 BASE_VARS + opt_vars)
        frames.append(add_weather_features(df, opt_vars))
        time.sleep(0.15)
    wf = pd.concat(frames)
    return wf[~wf.index.duplicated(keep="last")]


def add_weather(samples, opt_vars):
    samples = samples.copy()
    samples["hour"] = samples["time_utc"].dt.floor("h")
    samples["cell_lat"] = (np.round(samples["lat"] / GRID_DEG) * GRID_DEG).round(2)
    samples["cell_lon"] = (np.round(samples["lon"] / GRID_DEG) * GRID_DEG).round(2)
    parts = []
    groups = list(samples.groupby(["cell_lat", "cell_lon"]))
    for k, ((clat, clon), g) in enumerate(groups, 1):
        log.info("Cuaca sel grid %d/%d (%.2f, %.2f) - %d sampel", k, len(groups), clat, clon, len(g))
        wf = weather_features_for_cell(clat, clon, g["hour"], opt_vars)
        parts.append(g.join(wf, on="hour"))
    out = pd.concat(parts).sort_index()
    return out.dropna(subset=["rain_1h", "pressure_hpa", "rh_2m"]).drop(columns=["hour", "cell_lat", "cell_lon"])


# --------------------------------------------------------------------------- #
# 3) ELEVASI - Open-Meteo Elevation API
# --------------------------------------------------------------------------- #
def get_elevations(lats, lons):
    path = CACHE_DIR / "elevation_cache.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    keys = [f"{a:.4f},{b:.4f}" for a, b in zip(lats, lons)]
    missing = sorted({k for k in keys if k not in cache})
    for i in range(0, len(missing), 100):             # maksimum 100 koordinat / request
        batch = missing[i:i + 100]
        params = {"latitude": ",".join(k.split(",")[0] for k in batch),
                  "longitude": ",".join(k.split(",")[1] for k in batch)}
        js = http_json(ELEVATION_URL, params=params)
        for k, v in zip(batch, js["elevation"]):
            cache[k] = v
        time.sleep(0.25)
    if missing:
        path.write_text(json.dumps(cache))
    return np.array([cache[k] for k in keys], dtype=float)


# --------------------------------------------------------------------------- #
# 4) SUNGAI / KANAL - OpenStreetMap (Overpass)
# --------------------------------------------------------------------------- #
def fetch_waterways():
    """Unduh geometri waterway (river/stream/canal/drain) Jabodetabek, dibagi 2x2 tile."""
    path = CACHE_DIR / "waterways.json"
    if path.exists():
        return json.loads(path.read_text())
    s, w, n, e = BBOX
    lat_mid, lon_mid = (s + n) / 2, (w + e) / 2
    tiles = [(s, w, lat_mid, lon_mid), (s, lon_mid, lat_mid, e),
             (lat_mid, w, n, lon_mid), (lat_mid, lon_mid, n, e)]
    ways = {}
    for (a, b, c, d) in tiles:
        q = (f'[out:json][timeout:180];'
             f'way["waterway"~"^(river|stream|canal|drain)$"]({a},{b},{c},{d});out geom;')
        js = None
        for url in OVERPASS_URLS:
            try:
                js = http_json(url, method="POST", data={"data": q}, timeout=240)
                break
            except APIError as ex:
                log.warning("Overpass %s gagal: %s", url, ex)
        if js is None:
            raise RuntimeError("Semua server Overpass gagal. Coba lagi beberapa menit lagi.")
        for el in js.get("elements", []):
            if el.get("type") == "way" and el.get("geometry"):
                kind = "sungai" if el["tags"]["waterway"] in ("river", "stream") else "kanal"
                ways[el["id"]] = {"kind": kind,
                                  "coords": [[p["lat"], p["lon"]] for p in el["geometry"]]}
        log.info("Overpass tile selesai, total way unik: %d", len(ways))
        time.sleep(2)
    out = list(ways.values())
    path.write_text(json.dumps(out))
    return out


class WaterwayIndex:
    """Indeks jarak minimum (perkiraan) ke sungai/kanal. Garis OSM dipadatkan tiap
    ~30 m lalu dicari titik terdekat dengan KD-tree pada koordinat meter lokal."""
    LAT0 = -6.2

    def __init__(self, ways, spacing_m=30.0):
        pts = {"sungai": [], "kanal": []}
        for w in ways:
            xy = self._proj(np.array(w["coords"])[:, 0], np.array(w["coords"])[:, 1])
            dense = [xy[:1]]
            for a, b in zip(xy[:-1], xy[1:]):
                k = max(1, int(math.ceil(np.hypot(*(b - a)) / spacing_m)))
                t = np.linspace(0, 1, k + 1)[1:, None]
                dense.append(a + (b - a) * t)
            pts[w["kind"]].append(np.vstack(dense))
        self.trees = {k: (cKDTree(np.vstack(v)) if v else None) for k, v in pts.items()}

    def _proj(self, lat, lon):
        x = (np.asarray(lon) - 106.8) * 111320.0 * math.cos(math.radians(self.LAT0))
        y = (np.asarray(lat) - self.LAT0) * 110574.0
        return np.column_stack([x, y])

    def distances(self, lat, lon):
        xy = self._proj(lat, lon)
        res = {}
        for k, tree in self.trees.items():
            res[k] = tree.query(xy)[0] if tree is not None else np.full(len(xy), 20000.0)
        res["min"] = np.minimum(res["sungai"], res["kanal"])
        return res


def add_geo_features(df, ww):
    df = df.copy()
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    dlat = 500 / 110574.0
    dlon = 500 / (111320.0 * np.cos(np.radians(lat)))
    all_lat = np.concatenate([lat, lat + dlat, lat - dlat, lat, lat])
    all_lon = np.concatenate([lon, lon, lon, lon + dlon, lon - dlon])
    e = get_elevations(all_lat, all_lon).reshape(5, len(df))
    df["elevation_m"] = e[0]
    df["elev_rel_500m"] = e[0] - e[1:].mean(axis=0)      # <0 : cekungan relatif sekitarnya
    df["elev_diff_min_500m"] = e[0] - e[1:].min(axis=0)
    d = ww.distances(lat, lon)
    df["dist_sungai_m"] = d["sungai"]
    df["dist_kanal_m"] = d["kanal"]
    df["dist_waterway_min_m"] = d["min"]
    return df


def add_time_features(df):
    wib = df["time_utc"] + pd.Timedelta(hours=7)
    df = df.copy()
    df["hour_wib"] = wib.dt.hour
    df["month"] = wib.dt.month
    df["dayofweek"] = wib.dt.dayofweek
    return df


def build_feature_table(samples, opt_vars, ww):
    t = add_weather(samples, opt_vars)
    t = add_geo_features(t, ww)
    return add_time_features(t)


# --------------------------------------------------------------------------- #
# 5) PELATIHAN XGBOOST
# --------------------------------------------------------------------------- #
META_COLS = ["time_utc", "lat", "lon", "flood_depth_cm", "is_flood"]


def kategori(depth_cm):
    if depth_cm < 5:
        return "Aman / tidak banjir"
    if depth_cm < 30:
        return "Rendah (genangan)"
    if depth_cm < 70:
        return "Sedang"
    if depth_cm < 150:
        return "Tinggi"
    return "Sangat tinggi"


def train(start=START_DATE, end=END_DATE):
    rng = np.random.default_rng(SEED)
    pos = fetch_petabencana(start, end)
    pos = pos[(pos["time_utc"] >= start) & (pos["time_utc"] <= pd.Timestamp(end) + pd.Timedelta(days=1))]
    log.info("Laporan banjir berkedalaman: %d", len(pos))
    neg = make_negatives(pos, NEG_RATIO, rng)
    pos["is_flood"], neg["is_flood"] = 1, 0
    samples = pd.concat([pos, neg], ignore_index=True)
    log.info("Sampel: %d banjir + %d non-banjir", len(pos), len(neg))

    opt_vars = probe_optional_vars()
    ww = WaterwayIndex(fetch_waterways())
    data = build_feature_table(samples, opt_vars, ww)
    data = data.reset_index(drop=True)
    data.to_csv(CACHE_DIR / "dataset_fitur.csv", index=False)

    features = [c for c in data.columns if c not in META_COLS]
    X, y = data[features], data["flood_depth_cm"]

    # Split 80:20 -- dikelompokkan per hari agar laporan dari kejadian yang sama
    # tidak bocor ke data uji (hasil lebih jujur dibanding split acak biasa).
    groups = data["time_utc"].dt.date.astype(str)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    log.info("Train: %d | Test: %d | Fitur: %d", len(X_tr), len(X_te), len(features))

    model = XGBRegressor(
        n_estimators=600, learning_rate=0.05, max_depth=6, min_child_weight=3,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        objective="reg:squarederror", tree_method="hist", random_state=SEED, n_jobs=-1,
    )
    model.fit(X_tr, y_tr)

    pred = np.clip(model.predict(X_te), 0, None)
    mae = mean_absolute_error(y_te, pred)
    rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
    base = np.full(len(y_te), y_tr.mean())
    print("\n" + "=" * 50)
    print(f"MAE  : {mae:.2f} cm")
    print(f"RMSE : {rmse:.2f} cm")
    print(f"(Baseline rata-rata -> MAE {mean_absolute_error(y_te, base):.2f} cm, "
          f"RMSE {float(np.sqrt(mean_squared_error(y_te, base))):.2f} cm)")
    print("=" * 50)
    imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print("\n10 fitur terpenting:\n", imp.head(10).round(4).to_string())

    joblib.dump({"model": model, "features": features, "opt_vars": opt_vars}, MODEL_PATH)
    log.info("Model disimpan ke %s", MODEL_PATH)

    i = 0
    print(f"\nContoh data uji -> aktual {y_te.iloc[i]:.1f} cm | prediksi {pred[i]:.1f} cm "
          f"({kategori(pred[i])})")
    return model


# --------------------------------------------------------------------------- #
# 6) FUNGSI PREDIKSI UNTUK SATU DATA BANJIR
# --------------------------------------------------------------------------- #
def predict_flood(lat, lon, waktu, model_path=MODEL_PATH, tz_input="Asia/Jakarta"):
    """
    Prediksi kedalaman genangan (cm) untuk satu titik & waktu.

    Parameter
    ---------
    lat, lon : koordinat titik (derajat desimal)
    waktu    : str / datetime / pandas.Timestamp. Tanpa zona waktu -> dianggap WIB.
    Return   : dict {kedalaman_cm, kategori, fitur{...}}

    Catatan: memakai Archive API sehingga waktu harus >= ~5 hari yang lalu.
    """
    s, w, n, e = BBOX
    if not (s <= lat <= n and w <= lon <= e):
        log.warning("Koordinat di luar bounding box Jabodetabek; akurasi bisa menurun.")
    bundle = joblib.load(model_path)

    ts = pd.Timestamp(waktu)
    ts = (ts.tz_localize(tz_input) if ts.tzinfo is None else ts).tz_convert("UTC").tz_localize(None)
    ts = ts.floor("h")
    if ts > pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=5):
        raise ValueError("Archive API baru tersedia dengan jeda ±5 hari; gunakan waktu yang lebih lampau.")

    row = pd.DataFrame([{"time_utc": ts, "lat": float(lat), "lon": float(lon)}])
    ww = WaterwayIndex(fetch_waterways())
    feat = build_feature_table(row, bundle["opt_vars"], ww)
    if feat.empty:
        raise RuntimeError("Data cuaca untuk waktu/lokasi tersebut tidak tersedia.")

    X = feat.reindex(columns=bundle["features"])
    depth = float(max(0.0, bundle["model"].predict(X)[0]))
    return {
        "waktu_utc": str(ts),
        "lat": lat, "lon": lon,
        "kedalaman_cm": round(depth, 1),
        "kategori": kategori(depth),
        "fitur": {k: (None if pd.isna(v) else round(float(v), 3)) for k, v in X.iloc[0].items()},
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Prediksi banjir Jabodetabek (XGBoost)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("latih", help="ambil data, latih model, tampilkan MAE & RMSE")
    a.add_argument("--mulai", default=START_DATE)
    a.add_argument("--akhir", default=END_DATE)

    b = sub.add_parser("prediksi", help="prediksi satu titik & waktu")
    b.add_argument("--lat", type=float, required=True)
    b.add_argument("--lon", type=float, required=True)
    b.add_argument("--waktu", required=True, help='contoh: "2020-01-01 06:00" (WIB)')

    args = ap.parse_args()
    if args.cmd == "latih":
        train(args.mulai, args.akhir)
    else:
        res = predict_flood(args.lat, args.lon, args.waktu)
        fitur = res.pop("fitur")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        print("\nFitur utama:", json.dumps(
            {k: fitur[k] for k in ("rain_sum_24h", "rain_sum_72h", "elevation_m",
                                   "elev_rel_500m", "dist_sungai_m", "dist_kanal_m") if k in fitur},
            indent=2))


if __name__ == "__main__":
    main()
