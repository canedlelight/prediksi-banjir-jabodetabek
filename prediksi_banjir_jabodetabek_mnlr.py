#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prediksi potensi banjir Jabodetabek dengan MNLR (Multinomial Logistic Regression)
================================================================================

Sumber data (sama dengan versi XGBoost)
---------------------------------------
* Laporan historis banjir : PetaBencana.id  (kedalaman genangan, cm)
* Cuaca per jam           : Open-Meteo Archive API (curah hujan, kelembapan relatif,
                            tekanan permukaan, runoff / sub-surface runoff bila tersedia)
* Elevasi tanah (mdpl)    : Open-Meteo Elevation API
* Jarak ke sungai/kanal   : OpenStreetMap via Overpass API (fitur waterway)

Target (kelas) -- kedalaman genangan dikelompokkan menjadi 5 kelas ordinal:
    0 Aman / tidak banjir (< 5 cm)   1 Rendah (5-30)   2 Sedang (30-70)
    3 Tinggi (70-150)                4 Sangat tinggi (>= 150)

Metrik evaluasi: Log Loss, Quadratic Weighted Kappa (QWK), dan Matthews Correlation
Coefficient (MCC), masing-masing dibandingkan dengan baseline sederhana.

Instalasi:
    pip install requests pandas numpy scipy scikit-learn joblib

Pemakaian:
    python prediksi_banjir_jabodetabek_mnlr.py latih
    python prediksi_banjir_jabodetabek_mnlr.py latih --mulai 2020-01-01 --akhir 2024-12-31
    python prediksi_banjir_jabodetabek_mnlr.py prediksi --lat -6.2247 --lon 106.8656 --waktu "2020-01-01 06:00"

Waktu input prediksi dianggap WIB (Asia/Jakarta) bila tanpa zona waktu.
Semua respons API di-cache di ./cache_banjir (folder yang sama dengan versi XGBoost,
sehingga cache bisa dipakai bersama).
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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, log_loss, matthews_corrcoef
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# --------------------------------------------------------------------------- #
# KONFIGURASI
# --------------------------------------------------------------------------- #
BBOX = (-6.75, 106.40, -5.95, 107.25)      # (selatan, barat, utara, timur) Jabodetabek
START_DATE = "2020-01-01"
END_DATE = "2024-12-31"

CACHE_DIR = Path("cache_banjir")
MODEL_PATH = Path("model_banjir_mnlr.joblib")
CACHE_DIR.mkdir(exist_ok=True)

PETABENCANA_URL = "https://data.petabencana.id/reports/archive"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

BASE_VARS = ["precipitation", "relative_humidity_2m", "surface_pressure"]
OPTIONAL_VARS = {                    # variabel opsional (diuji dulu) -> cara agregasi
    "runoff": "sum",
    "surface_runoff": "sum",
    "sub_surface_runoff": "sum",
    "soil_moisture_0_to_7cm": "mean",
}

GRID_DEG = 0.1          # resolusi grid cuaca (≈ ERA5-Land) untuk menghemat request
# Pembulatan koordinat saat menanyakan elevasi. Data elevasi Open-Meteo berasal dari DEM
# beresolusi ~90 m, jadi 3 desimal (~110 m) sudah sepadan dengan datanya dan menghemat
# ~2,4x request API. Pakai 4 (~11 m) bila ingin presisi penuh dan kuota API mencukupi.
ELEV_ROUND = 3
# Open-Meteo membatasi request per jam. Batas itu pulih di awal jam berikutnya, jadi skrip
# bersedia menunggu sebanyak ini kali (masing-masing < 1 jam) sebelum menyerah.
MAKS_TUNGGU_JAM = 3
LOOKBACK_DAYS = 4       # data cuaca sebelum kejadian (akumulasi 72 jam)
NEG_RATIO = 1.0         # rasio sampel "tidak banjir" terhadap laporan banjir
MAX_DEPTH_CM = 500
SEED = 42

# Kelas ordinal MNLR
CLASS_NAMES = ["Aman / tidak banjir", "Rendah (genangan)", "Sedang", "Tinggi", "Sangat tinggi"]
CLASS_EDGES = [5, 30, 70, 150]                        # batas kedalaman (cm)
DEFAULT_CLASS_DEPTH = np.array([0.0, 17.5, 50.0, 110.0, 200.0])   # cadangan bila kelas tak ada di data latih
N_CLASS = len(CLASS_NAMES)

# Bobot kelas untuk LogisticRegression. None = probabilitas lebih terkalibrasi (cocok untuk
# Log Loss). Isi "balanced" bila ingin kelas langka lebih terdeteksi (QWK/MCC bisa naik,
# tetapi Log Loss biasanya memburuk karena probabilitas jadi bias).
CLASS_WEIGHT = None

# Fitur bernilai non-negatif & miring ke kanan -> di-log1p sebelum standardisasi
LOG_PREFIXES = ("rain_", "dist_", "runoff", "surface_runoff", "sub_surface_runoff")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("banjir")


# --------------------------------------------------------------------------- #
# UTILITAS HTTP + CACHE
# --------------------------------------------------------------------------- #
class APIError(Exception):
    pass


class KuotaHarianHabis(APIError):
    """Kuota harian API sudah habis -- menunggu/mengulang tidak akan menolong hari ini."""


def detik_ke_jam_berikutnya(pad=120):
    """Berapa detik sampai awal jam UTC berikutnya (+ tenggang), untuk menunggu reset
    kuota per jam Open-Meteo."""
    now = pd.Timestamp.now(tz="UTC")
    return max(60, int(((now + pd.Timedelta(hours=1)).floor("h") - now).total_seconds()) + pad)


def http_json(url, params=None, method="GET", data=None, retries=6, timeout=180,
              tunggu_jam=MAKS_TUNGGU_JAM):
    """HTTP dengan retry + exponential backoff (429/5xx).

    Tiga jenis HTTP 429 dibedakan, karena penanganannya berbeda:
      * batas HARIAN  -> langsung gagal (KuotaHarianHabis); mengulang hari ini pasti gagal.
      * batas PER JAM -> tunggu sampai awal jam berikutnya lalu coba lagi, maksimal
                         `tunggu_jam` kali. Tidak memotong kuota retry biasa.
      * lainnya (mis. batas per menit) -> backoff eksponensial seperti 5xx.
    """
    last, i = None, 0
    while i < retries:
        try:
            r = requests.request(
                method, url, params=params, data=data, timeout=timeout,
                headers={"User-Agent": "flood-ml-jabodetabek/1.0"},
            )
        except requests.RequestException as e:
            last = e
            time.sleep(min(60, 2 ** i))
            i += 1
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 and "daily" in r.text.lower():
            # Batas HARIAN: mengulang hari ini pasti gagal lagi.
            raise KuotaHarianHabis(
                f"Kuota harian API habis: {r.text[:200].strip()} "
                "Data yang sudah terunduh tersimpan di cache_banjir/, jadi jalankan ulang "
                "perintah yang sama setelah kuota pulih (tengah malam UTC = 07.00 WIB) "
                "dan prosesnya akan melanjutkan dari titik terakhir."
            )
        if r.status_code == 429 and "hourly" in r.text.lower():
            # Batas PER JAM: pulih sendiri di jam berikutnya, jadi menunggu memang berguna.
            if tunggu_jam <= 0:
                raise APIError(
                    f"Batas API per jam masih tercapai setelah {MAKS_TUNGGU_JAM}x menunggu: "
                    f"{r.text[:200].strip()} Progres tersimpan di cache_banjir/; jalankan ulang "
                    "perintah yang sama nanti untuk melanjutkan."
                )
            tunggu_jam -= 1
            detik = detik_ke_jam_berikutnya()
            log.warning("Batas API per jam tercapai. Menunggu %.0f menit sampai kuota pulih "
                        "(sisa kesempatan menunggu: %d). Progres sudah tersimpan di cache.",
                        detik / 60, tunggu_jam)
            time.sleep(detik)
            continue                      # sengaja tidak menambah i: bukan kegagalan permintaan
        if r.status_code in (429, 500, 502, 503, 504):
            last = APIError(f"HTTP {r.status_code}")
            time.sleep(min(90, 5 * 2 ** i))
            i += 1
            continue
        raise APIError(f"HTTP {r.status_code}: {r.text[:200]}")
    raise APIError(f"Gagal mengakses {url}: {last}")


def tulis_json(path, obj, ensure_ascii=True):
    """Tulis JSON lewat file sementara lalu ganti nama (atomik), supaya cache tidak
    rusak bila proses terhenti di tengah penulisan."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=ensure_ascii), encoding="utf-8")
    tmp.replace(path)


def baca_json(path):
    """Baca cache JSON. Bila file rusak/tidak terbaca -> hapus & kembalikan None
    agar datanya diambil ulang, bukan menggagalkan seluruh proses."""
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
        log.warning("Cache %s rusak (%s) -> dihapus & diambil ulang", path.name, type(ex).__name__)
        try:
            path.unlink()
        except OSError:
            pass
        return None


def cached_http(prefix, url, params=None, method="GET", data=None):
    key = hashlib.md5(json.dumps([url, params, data], sort_keys=True, default=str).encode()).hexdigest()
    path = CACHE_DIR / f"{prefix}_{key}.json"
    if path.exists():
        js = baca_json(path)
        if js is not None:
            return js
    js = http_json(url, params=params, method=method, data=data)
    tulis_json(path, js)
    return js


# --------------------------------------------------------------------------- #
# 1) LAPORAN BANJIR - PetaBencana
# --------------------------------------------------------------------------- #
def fetch_petabencana(start, end):
    """Arsip laporan banjir (per 30 hari) -> DataFrame [time_utc, lat, lon, flood_depth_cm]
    hanya untuk laporan yang punya kedalaman."""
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


def make_negatives(pos, ratio, rng, start=START_DATE, end=END_DATE):
    """Sampel 'tidak banjir' (kedalaman 0 -> kelas 0): lokasi sama dengan laporan banjir,
    waktu digeser 5-20 hari, tanpa laporan banjir di sekitarnya (±2 km, ±48 jam).

    `start`/`end` membatasi waktu sampel non-banjir dan HARUS mengikuti periode data latih.
    Bila dibiarkan pada konstanta modul sementara data latih berada di luar 2020-2024, semua
    calon sampel akan ditolak sehingga kelas 'Aman' hilang dari data latih."""
    n_target = int(len(pos) * ratio)
    if n_target == 0:
        return pos.iloc[0:0].copy()
    t = pos["time_utc"].to_numpy("datetime64[s]").astype("int64")
    la, lo = pos["lat"].to_numpy(), pos["lon"].to_numpy()
    t_min, t_max = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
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
        tersimpan = baca_json(path)
        if tersimpan is not None:
            return tersimpan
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
    tulis_json(path, ok)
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
    cache = (baca_json(path) or {}) if path.exists() else {}
    # Bulatkan dulu ke resolusi DEM: banyak titik berdekatan jadi satu permintaan yang sama.
    lats = np.round(np.asarray(lats, dtype=float), ELEV_ROUND)
    lons = np.round(np.asarray(lons, dtype=float), ELEV_ROUND)
    keys = [f"{a:.4f},{b:.4f}" for a, b in zip(lats, lons)]
    missing = sorted({k for k in keys if k not in cache})
    if missing:
        log.info("Elevasi: %d koordinat baru (%d sudah di cache), %d request",
                 len(missing), len(cache), -(-len(missing) // 100))
    for i in range(0, len(missing), 100):             # maksimum 100 koordinat / request
        batch = missing[i:i + 100]
        if i % 2000 == 0 and i:
            log.info("Elevasi %d/%d koordinat", i, len(missing))
        params = {"latitude": ",".join(k.split(",")[0] for k in batch),
                  "longitude": ",".join(k.split(",")[1] for k in batch)}
        js = http_json(ELEVATION_URL, params=params)
        for k, v in zip(batch, js["elevation"]):
            cache[k] = v
        tulis_json(path, cache)                   # simpan progres tiap batch (kuota bisa habis di tengah)
        time.sleep(0.25)
    return np.array([cache[k] for k in keys], dtype=float)


# --------------------------------------------------------------------------- #
# 4) SUNGAI / KANAL - OpenStreetMap (Overpass)
# --------------------------------------------------------------------------- #
def fetch_waterways():
    """Unduh geometri waterway (river/stream/canal/drain) Jabodetabek, dibagi 2x2 tile."""
    path = CACHE_DIR / "waterways.json"
    if path.exists():
        tersimpan = baca_json(path)
        if tersimpan is not None:
            return tersimpan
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
    tulis_json(path, out)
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
    """Fitur waktu siklik (sin/cos) -- lebih cocok untuk model linear daripada angka mentah."""
    wib = df["time_utc"] + pd.Timedelta(hours=7)
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * wib.dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * wib.dt.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * (wib.dt.month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (wib.dt.month - 1) / 12)
    return df


def build_feature_table(samples, opt_vars, ww):
    t = add_weather(samples, opt_vars)
    t = add_geo_features(t, ww)
    return add_time_features(t)


# --------------------------------------------------------------------------- #
# 5) KELAS & MODEL MNLR
# --------------------------------------------------------------------------- #
META_COLS = ["time_utc", "lat", "lon", "flood_depth_cm", "is_flood", "kelas"]
DATASET_CSV = "dataset_fitur_mnlr.csv"


def baca_dataset(path):
    """Baca dataset fitur hasil train().

    Jangan memakai pd.read_csv(..., parse_dates=["time_utc"]) secara langsung: kolom itu
    bisa memuat dua format sekaligus (laporan banjir menyertakan milidetik, sampel
    non-banjir buatan tidak). Menghadapi format campur, pandas 3 menyerah TANPA error dan
    meninggalkan kolomnya sebagai teks, sehingga .dt baru gagal jauh di belakang.
    """
    df = pd.read_csv(path)
    df["time_utc"] = pd.to_datetime(df["time_utc"], format="mixed")
    return df


def depth_to_class(depth):
    """Kedalaman (cm) -> indeks kelas 0..4."""
    return np.digitize(np.asarray(depth, dtype=float), CLASS_EDGES)


def kategori(depth_cm):
    return CLASS_NAMES[int(depth_to_class(depth_cm))]


def is_log_col(c):
    return c.startswith(LOG_PREFIXES)


def prep(X, log_cols):
    """Pastikan kolom yang akan di-log1p tidak negatif."""
    X = X.copy()
    if log_cols:
        X[log_cols] = X[log_cols].clip(lower=0)
    return X


def build_pipeline(features):
    log_cols = [c for c in features if is_log_col(c)]
    other = [c for c in features if c not in log_cols]
    log_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("log", FunctionTransformer(np.log1p)),
                         ("sc", StandardScaler())])
    oth_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler())])
    prep_ct = ColumnTransformer([("log", log_pipe, log_cols), ("oth", oth_pipe, other)])
    # Pada lbfgs, LogisticRegression dengan >2 kelas otomatis memakai loss multinomial (softmax)
    clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=3000, class_weight=CLASS_WEIGHT)
    return Pipeline([("prep", prep_ct), ("clf", clf)]), log_cols, log_cols + other


def proba_full(pipe, X):
    """Probabilitas untuk kelima kelas (kelas yang tak ada di data latih -> 0)."""
    p = pipe.predict_proba(X)
    full = np.zeros((len(X), N_CLASS))
    full[:, pipe.classes_] = p
    return full


def evaluate_metrics(y_true, proba, y_train):
    """Hitung Log Loss, QWK, dan MCC beserta baseline-nya.

    y_true  : kelas aktual data uji (0..4)
    proba   : probabilitas (n, 5) hasil model untuk semua kelas
    y_train : kelas data latih, untuk membuat baseline (prior kelas, Laplace smoothing)
    """
    labels = list(range(N_CLASS))
    pred = proba.argmax(axis=1)
    prior = np.bincount(y_train, minlength=N_CLASS) + 1.0
    prior = prior / prior.sum()
    base_proba = np.tile(prior, (len(y_true), 1))
    base_pred = np.full(len(y_true), int(prior.argmax()))
    return {
        "log_loss": float(log_loss(y_true, proba, labels=labels)),
        "qwk": float(cohen_kappa_score(y_true, pred, weights="quadratic", labels=labels)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "baseline_log_loss": float(log_loss(y_true, base_proba, labels=labels)),
        "baseline_qwk": float(cohen_kappa_score(y_true, base_pred, weights="quadratic", labels=labels)),
        "baseline_mcc": float(matthews_corrcoef(y_true, base_pred)),
    }


def train(start=START_DATE, end=END_DATE):
    rng = np.random.default_rng(SEED)
    pos = fetch_petabencana(start, end)
    pos = pos[(pos["time_utc"] >= start) & (pos["time_utc"] <= pd.Timestamp(end) + pd.Timedelta(days=1))]
    log.info("Laporan banjir berkedalaman: %d", len(pos))
    neg = make_negatives(pos, NEG_RATIO, rng, start, end)
    pos["is_flood"], neg["is_flood"] = 1, 0
    samples = pd.concat([pos, neg], ignore_index=True)
    log.info("Sampel: %d banjir + %d non-banjir", len(pos), len(neg))

    opt_vars = probe_optional_vars()
    ww = WaterwayIndex(fetch_waterways())
    data = build_feature_table(samples, opt_vars, ww).reset_index(drop=True)
    data["kelas"] = depth_to_class(data["flood_depth_cm"])
    # date_format seragam supaya kolom time_utc tidak campur (lihat baca_dataset()).
    data.to_csv(CACHE_DIR / DATASET_CSV, index=False, date_format="%Y-%m-%d %H:%M:%S")

    features = [c for c in data.columns if c not in META_COLS]
    pipe, log_cols, names = build_pipeline(features)
    X = prep(data[features], log_cols)
    y_cls, y_depth = data["kelas"].to_numpy(), data["flood_depth_cm"].to_numpy()

    # Split 80:20 -- dikelompokkan per hari agar laporan dari kejadian yang sama
    # tidak bocor ke data uji.
    groups = data["time_utc"].dt.date.astype(str)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y_cls, groups))
    if len(np.unique(y_cls[tr])) < 2:
        raise RuntimeError("Data latih hanya memuat satu kelas; perluas periode data.")
    log.info("Train: %d | Test: %d | Fitur: %d", len(tr), len(te), len(features))
    print("\nSebaran kelas (latih / uji):")
    for k, nm in enumerate(CLASS_NAMES):
        print(f"  {k} {nm:<22} {int((y_cls[tr] == k).sum()):>6} / {int((y_cls[te] == k).sum()):>6}")

    pipe.fit(X.iloc[tr], y_cls[tr])

    # kedalaman representatif tiap kelas = rata-rata kedalaman asli di data latih
    class_depth = DEFAULT_CLASS_DEPTH.copy()
    for k in range(N_CLASS):
        m_ = y_cls[tr] == k
        if m_.any():
            class_depth[k] = y_depth[tr][m_].mean()

    # ------------------------- evaluasi ------------------------- #
    proba = proba_full(pipe, X.iloc[te])
    pred_cls = proba.argmax(axis=1)
    t_cls, t_depth = y_cls[te], y_depth[te]
    res = evaluate_metrics(t_cls, proba, y_cls[tr])

    print("\n" + "=" * 64)
    print("METRIK EVALUASI (data uji)            model    baseline")
    print("-" * 64)
    print(f"Log Loss (lebih kecil = lebih baik)   {res['log_loss']:7.3f}   {res['baseline_log_loss']:7.3f}")
    print(f"QWK      (1 = sempurna, 0 = acak)     {res['qwk']:7.3f}   {res['baseline_qwk']:7.3f}")
    print(f"MCC      (1 = sempurna, 0 = acak)     {res['mcc']:7.3f}   {res['baseline_mcc']:7.3f}")
    print("=" * 64)
    print("Baseline = selalu memakai sebaran kelas data latih / kelas mayoritas.")
    print("\nConfusion matrix (baris = aktual, kolom = prediksi):")
    print(pd.DataFrame(confusion_matrix(t_cls, pred_cls, labels=range(N_CLASS)),
                       index=[f"akt_{k}" for k in range(N_CLASS)],
                       columns=[f"prd_{k}" for k in range(N_CLASS)]).to_string())

    # Koefisien: rata-rata |koefisien| tiap fitur lintas kelas (fitur sudah distandardisasi)
    coef = pipe.named_steps["clf"].coef_
    if coef.shape[1] == len(names):
        imp = pd.Series(np.abs(coef).mean(axis=0), index=names).sort_values(ascending=False)
        print("10 fitur paling berpengaruh (rata-rata |koefisien|):\n", imp.head(10).round(3).to_string())

    joblib.dump({"pipeline": pipe, "features": features, "log_cols": log_cols,
                 "opt_vars": opt_vars, "class_depth": class_depth}, MODEL_PATH)
    log.info("Model disimpan ke %s", MODEL_PATH)

    i = 0
    print(f"\nContoh data uji -> aktual {t_depth[i]:.1f} cm ({CLASS_NAMES[t_cls[i]]}) | "
          f"prediksi {CLASS_NAMES[pred_cls[i]]} (P={proba[i].max():.2f})")
    return pipe


# --------------------------------------------------------------------------- #
# 6) FUNGSI PREDIKSI UNTUK SATU DATA BANJIR
# --------------------------------------------------------------------------- #
def predict_flood(lat, lon, waktu, model_path=MODEL_PATH, tz_input="Asia/Jakarta"):
    """
    Prediksi kelas banjir untuk satu titik & waktu.

    Parameter
    ---------
    lat, lon : koordinat titik (derajat desimal)
    waktu    : str / datetime / pandas.Timestamp. Tanpa zona waktu -> dianggap WIB.
    Return   : dict {kelas, kategori, probabilitas{...}, potensi_banjir,
                     perkiraan_kedalaman_cm, fitur{...}}

    Catatan:
    * potensi_banjir = P(kelas >= 1) = 1 - P(Aman). Karena data latih memuat sampel
      non-banjir buatan (NEG_RATIO), nilainya adalah skor relatif, bukan peluang
      kejadian nyata.
    * Memakai Archive API sehingga waktu harus >= ~5 hari yang lalu.
    """
    s, w, n, e = BBOX
    if not (s <= lat <= n and w <= lon <= e):
        log.warning("Koordinat di luar bounding box Jabodetabek; akurasi bisa menurun.")
    bundle = joblib.load(model_path)

    ts = pd.Timestamp(waktu)
    ts = (ts.tz_localize(tz_input) if ts.tzinfo is None else ts).tz_convert("UTC").tz_localize(None)
    ts = ts.floor("h")
    if ts > pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=5):
        raise ValueError("Archive API baru tersedia dengan jeda ±5 hari; gunakan waktu yang lebih lampau.")

    row = pd.DataFrame([{"time_utc": ts, "lat": float(lat), "lon": float(lon)}])
    ww = WaterwayIndex(fetch_waterways())
    feat = build_feature_table(row, bundle["opt_vars"], ww)
    if feat.empty:
        raise RuntimeError("Data cuaca untuk waktu/lokasi tersebut tidak tersedia.")

    X = prep(feat.reindex(columns=bundle["features"]), bundle["log_cols"])
    proba = proba_full(bundle["pipeline"], X)[0]
    k = int(proba.argmax())
    return {
        "waktu_utc": str(ts),
        "lat": lat, "lon": lon,
        "kelas": k,
        "kategori": CLASS_NAMES[k],
        "probabilitas": {nm: round(float(p), 4) for nm, p in zip(CLASS_NAMES, proba)},
        "potensi_banjir": round(float(1.0 - proba[0]), 4),
        "perkiraan_kedalaman_cm": round(float(proba @ bundle["class_depth"]), 1),
        "fitur": {c: (None if pd.isna(v) else round(float(v), 3)) for c, v in X.iloc[0].items()},
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Prediksi banjir Jabodetabek (MNLR)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("latih", help="ambil data, latih model, tampilkan Log Loss, QWK & MCC")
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
