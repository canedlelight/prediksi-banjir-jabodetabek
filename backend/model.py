import argparse
import hashlib
import json
import logging
import math
import time
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, cohen_kappa_score, confusion_matrix,
                             log_loss, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Semua path dijangkarkan ke akar repositori: tanpa ini, menjalankan skrip dari folder
# lain membuat cache_banjir/ tidak terbaca dan seluruh unduhan API terulang dari nol.
AKAR = Path(__file__).resolve().parent.parent

BBOX = (-6.75, 106.40, -5.95, 107.25)
START_DATE = "2020-01-01"
END_DATE = "2024-12-31"

CACHE_DIR = AKAR / "cache_banjir"
MODEL_PATH = AKAR / "model_banjir_mnlr.joblib"
CACHE_DIR.mkdir(exist_ok=True)

PETABENCANA_URL = "https://data.petabencana.id/reports/archive"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

BASE_VARS = ["precipitation", "relative_humidity_2m", "surface_pressure"]
OPTIONAL_VARS = {
    "runoff": "sum",
    "surface_runoff": "sum",
    "sub_surface_runoff": "sum",
    "soil_moisture_0_to_7cm": "mean",
}

GRID_DEG = 0.1
# Pembulatan koordinat elevasi. Data Open-Meteo berasal dari DEM ~90 m, jadi 3 desimal
# (~110 m) sepadan dengan datanya dan menghemat ~2,4x kuota. Pakai 4 untuk presisi penuh.
ELEV_ROUND = 3
# Batas API per jam pulih di awal jam UTC berikutnya, jadi menunggu berguna. Batas HARIAN
# tidak: itu dilempar sebagai KuotaHarianHabis agar tidak menunggu sia-sia.
MAKS_TUNGGU_JAM = 3
LOOKBACK_DAYS = 4
NEG_RATIO = 1.0
MAX_DEPTH_CM = 500
SEED = 42

CLASS_NAMES = ["Aman / tidak banjir", "Rendah (genangan)", "Sedang", "Tinggi", "Sangat tinggi"]
CLASS_EDGES = [5, 30, 70, 150]
DEFAULT_CLASS_DEPTH = np.array([0.0, 17.5, 50.0, 110.0, 200.0])
N_CLASS = len(CLASS_NAMES)

CLASS_WEIGHT = None

LOG_PREFIXES = ("rain_", "dist_", "runoff", "surface_runoff", "sub_surface_runoff")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("banjir")


class APIError(Exception):
    pass


class KuotaHarianHabis(APIError):
    pass


def detik_ke_jam_berikutnya(pad=120):
    now = pd.Timestamp.now(tz="UTC")
    return max(60, int(((now + pd.Timedelta(hours=1)).floor("h") - now).total_seconds()) + pad)


def http_json(url, params=None, method="GET", data=None, retries=6, timeout=180,
              tunggu_jam=MAKS_TUNGGU_JAM):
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
            raise KuotaHarianHabis(
                f"Kuota harian API habis: {r.text[:200].strip()} "
                "Data yang sudah terunduh tersimpan di cache_banjir/, jadi jalankan ulang "
                "perintah yang sama setelah kuota pulih (tengah malam UTC = 07.00 WIB) "
                "dan prosesnya akan melanjutkan dari titik terakhir."
            )
        if r.status_code == 429 and "hourly" in r.text.lower():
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
            continue                     # sengaja tidak menambah i: menunggu bukan percobaan gagal
        if r.status_code in (429, 500, 502, 503, 504):
            last = APIError(f"HTTP {r.status_code}")
            time.sleep(min(90, 5 * 2 ** i))
            i += 1
            continue
        raise APIError(f"HTTP {r.status_code}: {r.text[:200]}")
    raise APIError(f"Gagal mengakses {url}: {last}")


# Tulis lewat berkas sementara lalu replace: proses yang mati di tengah penulisan pernah
# merusak 10 berkas cache dan menggagalkan seluruh pelatihan secara permanen.
def tulis_json(path, obj, ensure_ascii=True):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=ensure_ascii), encoding="utf-8")
    tmp.replace(path)


def baca_json(path):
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


def fetch_petabencana(start, end):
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


# start/end HARUS mengikuti periode data latih. Bila dibiarkan pada konstanta modul
# sementara data latih di luar rentang itu, sebagian besar sampel "Aman" akan ditolak.
def make_negatives(pos, ratio, rng, start=START_DATE, end=END_DATE):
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


def probe_optional_vars():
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


def get_elevations(lats, lons):
    path = CACHE_DIR / "elevation_cache.json"
    cache = (baca_json(path) or {}) if path.exists() else {}
    lats = np.round(np.asarray(lats, dtype=float), ELEV_ROUND)
    lons = np.round(np.asarray(lons, dtype=float), ELEV_ROUND)
    keys = [f"{a:.4f},{b:.4f}" for a, b in zip(lats, lons)]
    missing = sorted({k for k in keys if k not in cache})
    if missing:
        log.info("Elevasi: %d koordinat baru (%d sudah di cache), %d request",
                 len(missing), len(cache), -(-len(missing) // 100))
    for i in range(0, len(missing), 100):
        batch = missing[i:i + 100]
        if i % 2000 == 0 and i:
            log.info("Elevasi %d/%d koordinat", i, len(missing))
        params = {"latitude": ",".join(k.split(",")[0] for k in batch),
                  "longitude": ",".join(k.split(",")[1] for k in batch)}
        js = http_json(ELEVATION_URL, params=params)
        for k, v in zip(batch, js["elevation"]):
            cache[k] = v
        tulis_json(path, cache)
        time.sleep(0.25)
    return np.array([cache[k] for k in keys], dtype=float)


def fetch_waterways():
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
    df["elev_rel_500m"] = e[0] - e[1:].mean(axis=0)
    df["elev_diff_min_500m"] = e[0] - e[1:].min(axis=0)
    d = ww.distances(lat, lon)
    df["dist_sungai_m"] = d["sungai"]
    df["dist_kanal_m"] = d["kanal"]
    df["dist_waterway_min_m"] = d["min"]
    return df


def add_time_features(df):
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


META_COLS = ["time_utc", "lat", "lon", "flood_depth_cm", "is_flood", "kelas"]
DATASET_CSV = "dataset_fitur_mnlr.csv"


# Jangan pakai pd.read_csv(..., parse_dates=["time_utc"]): kolom itu bisa memuat dua format
# sekaligus, dan pandas 3 menyerah TANPA error lalu meninggalkannya sebagai teks.
def baca_dataset(path):
    df = pd.read_csv(path)
    df["time_utc"] = pd.to_datetime(df["time_utc"], format="mixed")
    return df


def depth_to_class(depth):
    return np.digitize(np.asarray(depth, dtype=float), CLASS_EDGES)


def kategori(depth_cm):
    return CLASS_NAMES[int(depth_to_class(depth_cm))]


def is_log_col(c):
    return c.startswith(LOG_PREFIXES)


def prep(X, log_cols):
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
    clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=3000, class_weight=CLASS_WEIGHT)
    return Pipeline([("prep", prep_ct), ("clf", clf)]), log_cols, log_cols + other


def proba_full(pipe, X):
    p = pipe.predict_proba(X)
    full = np.zeros((len(X), N_CLASS))
    full[:, pipe.classes_] = p
    return full


def evaluate_metrics(y_true, proba, y_train):
    labels = list(range(N_CLASS))
    pred = proba.argmax(axis=1)
    prior = np.bincount(y_train, minlength=N_CLASS) + 1.0
    prior = prior / prior.sum()
    base_proba = np.tile(prior, (len(y_true), 1))
    base_pred = np.full(len(y_true), int(prior.argmax()))
    hasil = {
        "log_loss": float(log_loss(y_true, proba, labels=labels)),
        "qwk": float(cohen_kappa_score(y_true, pred, weights="quadratic", labels=labels)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "baseline_log_loss": float(log_loss(y_true, base_proba, labels=labels)),
        "baseline_qwk": float(cohen_kappa_score(y_true, base_pred, weights="quadratic", labels=labels)),
        "baseline_mcc": float(matthews_corrcoef(y_true, base_pred)),
    }
    # Kemampuan nyata model adalah memisahkan banjir dari tidak banjir: model biner
    # yang dilatih khusus untuk itu memberi hasil identik (ROC-AUC 0,715 vs 0,714 di
    # uji kronologis), jadi skor biner 1 - P(Aman) ikut diukur sebagai metrik utama.
    # ROC-AUC & PR-AUC butuh dua kelas; kalau data uji hanya satu kelas, dilewati.
    y_bin = (np.asarray(y_true) > 0).astype(int)
    p_bin = 1.0 - proba[:, 0]
    hasil["prevalensi_banjir"] = float(y_bin.mean())
    hasil["brier_biner"] = float(np.mean((p_bin - y_bin) ** 2))
    if 0 < int(y_bin.sum()) < len(y_bin):
        hasil["roc_auc"] = float(roc_auc_score(y_bin, p_bin))
        hasil["pr_auc"] = float(average_precision_score(y_bin, p_bin))
        # Presisi & recall pada ambang 0,5: dua angka yang bisa dibaca orang awam
        # ("dari yang ditandai berisiko, sekian persen memang banjir"), dipakai
        # website supaya penjelasannya tidak perlu menyebut metrik teknis.
        tebak = p_bin >= 0.5
        hasil["recall_05"] = float(tebak[y_bin == 1].mean())
        if tebak.any():
            hasil["presisi_05"] = float(y_bin[tebak].mean())
    return hasil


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
    data.to_csv(CACHE_DIR / DATASET_CSV, index=False, date_format="%Y-%m-%d %H:%M:%S")

    features = [c for c in data.columns if c not in META_COLS]
    pipe, log_cols, names = build_pipeline(features)
    X = prep(data[features], log_cols)
    y_cls, y_depth = data["kelas"].to_numpy(), data["flood_depth_cm"].to_numpy()

    groups = data["time_utc"].dt.date.astype(str)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y_cls, groups))
    if len(np.unique(y_cls[tr])) < 2:
        raise RuntimeError("Data latih hanya memuat satu kelas; perluas periode data.")
    log.info("Train: %d | Test: %d | Fitur: %d", len(tr), len(te), len(features))
    print("\nSebaran kelas (latih / uji):")
    for k, nm in enumerate(CLASS_NAMES):
        print(f"  {k} {nm:<22} {int((y_cls[tr] == k).sum()):>6} / {int((y_cls[te] == k).sum()):>6}")

    pipe.fit(X.iloc[tr], y_cls[tr])

    class_depth = DEFAULT_CLASS_DEPTH.copy()
    for k in range(N_CLASS):
        m_ = y_cls[tr] == k
        if m_.any():
            class_depth[k] = y_depth[tr][m_].mean()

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
    if "roc_auc" in res:
        print(f"ROC-AUC  banjir/tidak (0,5 = acak)    {res['roc_auc']:7.3f}   {0.5:7.3f}")
        print(f"PR-AUC   banjir/tidak                 {res['pr_auc']:7.3f}   {res['prevalensi_banjir']:7.3f}")
        print(f"Brier    banjir/tidak (kecil lebih baik) {res['brier_biner']:4.3f}")
    print("=" * 64)
    print("Baseline = selalu memakai sebaran kelas data latih / kelas mayoritas;")
    print("untuk PR-AUC baseline = prevalensi banjir di data uji.")
    print("\nConfusion matrix (baris = aktual, kolom = prediksi):")
    print(pd.DataFrame(confusion_matrix(t_cls, pred_cls, labels=range(N_CLASS)),
                       index=[f"akt_{k}" for k in range(N_CLASS)],
                       columns=[f"prd_{k}" for k in range(N_CLASS)]).to_string())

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


def predict_flood(lat, lon, waktu, model_path=MODEL_PATH, tz_input="Asia/Jakarta"):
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


WEB_DATA = AKAR / "frontend" / "data"
NOMINATIM_LOOKUP = "https://nominatim.openstreetmap.org/lookup"
HEADERS = {"User-Agent": "banjir-jabodetabek-web/1.0 (skrip ekspor data riset)"}

MAKS_TITIK_PER_KECAMATAN = 7
N_CONTOH_UJI = 25

KOTA_JABODETABEK = ["Jakarta Pusat", "Jakarta Utara", "Jakarta Barat", "Jakarta Selatan",
                    "Jakarta Timur", "Kota Bogor", "Kabupaten Bogor", "Kota Depok", "Kota Tangerang",
                    "Kabupaten Tangerang", "Kota Tangerang Selatan", "Kota Bekasi", "Kabupaten Bekasi"]


ALIAS_KECAMATAN = {
    "Kota Bekasi": ["Bantargebang", "Bekasi Barat", "Bekasi Selatan", "Bekasi Timur", "Bekasi Utara",
                    "Jatiasih", "Jatisampurna", "Medan Satria", "Mustika Jaya", "Pondok Gede",
                    "Pondok Melati", "Rawalumbu"],
    "Kabupaten Bekasi": ["Babelan", "Bojongmangu", "Cabangbungin", "Cibarusah", "Cibitung",
                         "Cikarang Barat", "Cikarang Pusat", "Cikarang Selatan", "Cikarang Timur",
                         "Cikarang Utara", "Karangbahagia", "Kedungwaringin", "Muaragembong",
                         "Pebayuran", "Serang Baru", "Setu", "Sukakarya", "Sukatani", "Sukawangi",
                         "Tambelang", "Tambun Selatan", "Tambun Utara", "Tarumajaya"],
    "Kota Depok": ["Cilodong", "Cimanggis", "Sukmajaya"],
}
MIN_TITIK_SISA = 3
# Sumber batas pelengkap untuk kota yang kecamatannya tidak ada di OpenStreetMap.
# (berkas di CACHE_DIR, properti nama kecamatan, properti id unik)
# Poligon sumber resmi jauh lebih rapat daripada OSM (sampai 1.900 simpul per
# kecamatan melawan 84), sehingga wilayah.js membengkak dan ketelitian peta jadi
# tidak seragam. 0,00005 derajat ~ 5,6 m: di zoom maksimum (16) itu sekitar 2 px,
# jadi tak terlihat, tetapi memangkas sekitar 70% simpul.
SIMPLIFIKASI_DEG = 0.00005
# Sumber batas kecamatan di luar OSM.
#   ganti=False -> hanya menambal kecamatan yang belum punya batas (Bekasi).
#   ganti=True  -> poligon resmi MENGGANTI poligon OSM yang sudah ada. Dipakai DKI
#                  Jakarta, yang di OSM sangat kasar: median 46 simpul per kecamatan
#                  (Johar Baru cuma 9) melawan 2.148 di sumber resmi, sehingga Jakarta
#                  tampak bersudut di sebelah Bekasi yang berlekuk rinci.
#   kunci_kota/nilai_kota dipakai bila satu berkas memuat beberapa kota sekaligus.
SumberBatas = namedtuple("SumberBatas",
                         "berkas kunci_nama kunci_id kunci_kota nilai_kota ganti",
                         defaults=(None, None, False))

_DKI = "batas_kecamatan_dki.geojson"
BATAS_LOKAL = {
    "Kabupaten Bekasi": SumberBatas("batas_kecamatan_bekasikab.geojson", "KECAMATAN", "id_bps_kec"),
    "Kota Bekasi": SumberBatas("batas_kecamatan_bekasikota.geojson", "name", "kode_kec"),
    "Jakarta Pusat": SumberBatas(_DKI, "wadmkc", "kdcpum", "wadmkk", "JAKARTA PUSAT", True),
    "Jakarta Utara": SumberBatas(_DKI, "wadmkc", "kdcpum", "wadmkk", "JAKARTA UTARA", True),
    "Jakarta Barat": SumberBatas(_DKI, "wadmkc", "kdcpum", "wadmkk", "JAKARTA BARAT", True),
    "Jakarta Selatan": SumberBatas(_DKI, "wadmkc", "kdcpum", "wadmkk", "JAKARTA SELATAN", True),
    "Jakarta Timur": SumberBatas(_DKI, "wadmkc", "kdcpum", "wadmkk", "JAKARTA TIMUR", True),
}

# Ejaan yang dipakai proyek ketika sumber resmi menulis berbeda. Dicocokkan tanpa
# spasi dan huruf besar: "KALI DERES" -> "Kalideres", "SETIA BUDI" -> "Setiabudi".
EJAAN_KECAMATAN = ["Kalideres", "Setiabudi"]


def nama_resmi(tags):
    t = (tags.get("official_name") or tags.get("name") or "").lower().strip()
    t = t.replace("kota administrasi ", "").replace("kab. ", "kabupaten ").replace("kab ", "kabupaten ")
    return t.replace("tangeran selatan", "tangerang selatan")


def parameter_pipeline(bundle):
    pipe = bundle["pipeline"]
    ct, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    kolom, is_log, median, mean, scale = [], [], [], [], []
    for name, sub, cols in ct.transformers_:
        if name not in ("log", "oth") or len(cols) == 0 or isinstance(sub, str):
            continue
        imp, sc = sub.named_steps["imp"], sub.named_steps["sc"]
        stats = np.asarray(imp.statistics_, dtype=float)
        kept = [(c, s) for c, s in zip(cols, stats)
                if getattr(imp, "keep_empty_features", False) or not np.isnan(s)]
        if len(kept) != len(sc.mean_):
            raise RuntimeError(f"Jumlah kolom transformer '{name}' tidak cocok dengan scaler.")
        for (c, s), mu, sd in zip(kept, sc.mean_, sc.scale_):
            kolom.append(c)
            is_log.append(name == "log")
            median.append(0.0 if np.isnan(s) else float(s))
            mean.append(float(mu))
            scale.append(float(sd))

    coef = np.asarray(clf.coef_, dtype=float)
    intercept = np.asarray(clf.intercept_, dtype=float)
    classes = [int(k) for k in clf.classes_]
    if coef.shape[0] == 1 and len(classes) == 2:
        coef = np.vstack([np.zeros_like(coef[0]), coef[0]])
        intercept = np.array([0.0, intercept[0]])
    if coef.shape != (len(classes), len(kolom)):
        raise RuntimeError(f"Bentuk koefisien {coef.shape} tidak sesuai ({len(classes)}, {len(kolom)}).")
    return {"kolom": kolom, "log": is_log, "median": median, "mean": mean, "scale": scale,
            "kelas": classes, "coef": coef.tolist(), "intercept": intercept.tolist()}


def proba_dari_parameter(p, X):
    Z = np.empty((len(X), len(p["kolom"])))
    for j, c in enumerate(p["kolom"]):
        x = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float) if c in X else np.full(len(X), np.nan)
        if p["log"][j]:
            x = np.where(np.isnan(x), x, np.maximum(x, 0.0))
        x = np.where(np.isnan(x), p["median"][j], x)
        if p["log"][j]:
            x = np.log1p(x)
        Z[:, j] = (x - p["mean"][j]) / p["scale"][j]
    logit = Z @ np.asarray(p["coef"]).T + np.asarray(p["intercept"])
    logit -= logit.max(axis=1, keepdims=True)
    e = np.exp(logit)
    sub = e / e.sum(axis=1, keepdims=True)
    full = np.zeros((len(X), N_CLASS))
    full[:, p["kelas"]] = sub
    return full


def metrik_uji(bundle, dataset_csv):
    if not Path(dataset_csv).exists():
        return None, None
    data = baca_dataset(dataset_csv)
    features, log_cols = bundle["features"], bundle["log_cols"]
    X = prep(data[features], log_cols)
    y = data["kelas"].to_numpy()
    groups = data["time_utc"].dt.date.astype(str)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    proba = proba_full(bundle["pipeline"], X.iloc[te])
    r = evaluate_metrics(y[te], proba, y[tr])
    t = data["time_utc"]
    info = {**{k: round(v, 4) for k, v in r.items()},
            "n_latih": int(len(tr)), "n_uji": int(len(te)),
            "n_laporan_banjir": int((data["flood_depth_cm"] > 0).sum()),
            "periode_mulai": str(t.min().date()), "periode_akhir": str(t.max().date()),
            "sebaran_kelas": [int((y == k).sum()) for k in range(N_CLASS)]}
    contoh = data.iloc[te].sample(min(N_CONTOH_UJI, len(te)), random_state=SEED)
    return info, contoh


def ekspor_model(model_path, dataset_csv, out_dir):
    bundle = joblib.load(model_path)
    p = parameter_pipeline(bundle)
    metrik, contoh = metrik_uji(bundle, dataset_csv)

    if contoh is not None:
        X = contoh[bundle["features"]]
        ref = proba_full(bundle["pipeline"], prep(X, bundle["log_cols"]))
        ours = proba_dari_parameter(p, X)
        selisih = float(np.abs(ref - ours).max())
        if selisih > 1e-9:
            raise RuntimeError(f"Re-implementasi tidak cocok dengan sklearn (selisih {selisih:.2e}).")
        print(f"Verifikasi re-implementasi vs sklearn: selisih maks {selisih:.1e} ✓")
        uji = [{"fitur": {c: (None if pd.isna(v) else float(v)) for c, v in r.items()},
                "proba": [round(float(x), 12) for x in pr]}
               for (_, r), pr in zip(X.iterrows(), ref)]
    else:
        print(f"Peringatan: {dataset_csv} tidak ada -> metrik & contoh uji tidak diekspor.")
        uji = []

    rata_coef = np.abs(np.asarray(p["coef"])).mean(axis=0)
    urut = np.argsort(-rata_coef)
    model = {
        "versi": 1,
        "dibuat": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "algoritma": "Multinomial Logistic Regression (scikit-learn, softmax)",
        "fitur": bundle["features"],
        "opt_vars": bundle["opt_vars"],
        "nama_kelas": CLASS_NAMES,
        "batas_kelas_cm": CLASS_EDGES,
        "kedalaman_kelas": [round(float(v), 2) for v in bundle["class_depth"]],
        "grid_cuaca_derajat": GRID_DEG,
        **p,
        "faktor_utama": [{"fitur": p["kolom"][i], "bobot": round(float(rata_coef[i]), 4)} for i in urut[:8]],
        "metrik": metrik,
        "contoh_uji": uji,
    }
    path = Path(out_dir) / "model_mnlr.js"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("// Dibuat otomatis oleh: python backend/model.py ekspor - jangan diedit manual.\n"
                    f"window.MODEL_MNLR = {json.dumps(model, ensure_ascii=False, allow_nan=False)};\n",
                    encoding="utf-8")
    print(f"Model diekspor -> {path} ({path.stat().st_size / 1024:.0f} KB, {len(p['kolom'])} fitur, "
          f"kelas {p['kelas']})")
    return model


def daftar_relasi_admin():
    path = CACHE_DIR / "osm_admin_relasi.json"
    if path.exists():
        tersimpan = baca_json(path)
        if tersimpan is not None:
            return tersimpan
    s, w, n, e = BBOX
    q = (f'[out:json][timeout:180];rel["boundary"="administrative"]["admin_level"~"^(5|6)$"]'
         f'({s},{w},{n},{e});out tags;')
    js = None
    for url in OVERPASS_URLS:
        try:
            js = http_json(url, method="POST", data={"data": q}, timeout=240)
            break
        except APIError as ex:
            print(f"Overpass {url} gagal: {ex}")
    if js is None:
        raise RuntimeError("Semua server Overpass gagal; coba lagi beberapa menit lagi.")
    rel = [{"id": el["id"], "level": int(el["tags"]["admin_level"]),
            "nama": el["tags"].get("name:id") or el["tags"].get("name", ""), "tags": el["tags"]}
           for el in js.get("elements", []) if el.get("type") == "relation" and "tags" in el]
    tulis_json(path, rel, ensure_ascii=False)
    return rel


def poligon_nominatim(ids, threshold):
    path = CACHE_DIR / f"osm_poligon_{threshold}.json"
    cache = (baca_json(path) or {}) if path.exists() else {}
    kurang = [i for i in ids if str(i) not in cache]
    for k in range(0, len(kurang), 50):
        batch = kurang[k:k + 50]
        r = requests.get(NOMINATIM_LOOKUP, headers=HEADERS, timeout=120, params={
            "osm_ids": ",".join(f"R{i}" for i in batch), "format": "json",
            "polygon_geojson": 1, "polygon_threshold": threshold, "accept-language": "id"})
        r.raise_for_status()
        for item in r.json():
            cache[str(item["osm_id"])] = {"geojson": item.get("geojson"),
                                          "lat": float(item["lat"]), "lon": float(item["lon"])}
        tulis_json(path, cache)
        time.sleep(1.1)
    return {i: cache.get(str(i)) for i in ids}


def _rings(geom):
    if geom is None:
        return []
    if geom["type"] == "Polygon":
        return [np.asarray(r, dtype=float) for r in geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return [np.asarray(r, dtype=float) for poly in geom["coordinates"] for r in poly]
    return []


def di_dalam(geom, lon, lat):
    lon, lat = np.atleast_1d(lon).astype(float), np.atleast_1d(lat).astype(float)
    hasil = np.zeros(len(lon), dtype=bool)
    for ring in _rings(geom):
        x1, y1 = ring[:-1, 0], ring[:-1, 1]
        x2, y2 = ring[1:, 0], ring[1:, 1]
        for i in range(len(lon)):
            silang = ((y1 > lat[i]) != (y2 > lat[i])) & \
                     (lon[i] < (x2 - x1) * (lat[i] - y1) / np.where(y2 == y1, 1e-12, y2 - y1) + x1)
            if silang.sum() % 2 == 1:
                hasil[i] = ~hasil[i]
    return hasil


def titik_sampel(geom, lat0=None, lon0=None, n_maks=MAKS_TITIK_PER_KECAMATAN, n_grid=7, kecuali=()):
    s, w, n, e = BBOX
    rings = _rings(geom)
    if not rings:
        return [(lat0, lon0)] if (lat0 is not None and s <= lat0 <= n and w <= lon0 <= e) else []
    allpts = np.vstack(rings)
    lo_min, la_min = allpts.min(axis=0)
    lo_max, la_max = allpts.max(axis=0)
    langkah = max(lo_max - lo_min, la_max - la_min) / n_grid
    gx, gy = np.meshgrid(np.arange(lo_min + langkah / 2, lo_max, langkah),
                         np.arange(la_min + langkah / 2, la_max, langkah))
    gx, gy = gx.ravel(), gy.ravel()
    ok = (gy >= s) & (gy <= n) & (gx >= w) & (gx <= e)
    ok[ok] = di_dalam(geom, gx[ok], gy[ok])
    for g in kecuali:
        ok[ok] = ~di_dalam(g, gx[ok], gy[ok])
    kandidat = list(zip(gy[ok], gx[ok]))
    pusat_ok = (lat0 is not None and s <= lat0 <= n and w <= lon0 <= e
                and bool(di_dalam(geom, lon0, lat0)[0])
                and not any(di_dalam(g, lon0, lat0)[0] for g in kecuali))
    pilih = [(lat0, lon0)] if pusat_ok else ([kandidat.pop(0)] if kandidat else [])
    while kandidat and len(pilih) < n_maks:
        P = np.asarray(pilih)
        d = [min(np.hypot(P[:, 0] - a, P[:, 1] - b)) for a, b in kandidat]
        pilih.append(kandidat.pop(int(np.argmax(d))))
    return [(round(float(a), 4), round(float(b), 4)) for a, b in pilih]


def bulatkan_geom(geom, nd=5):
    def r(c):
        return [round(c[0], nd), round(c[1], nd)] if isinstance(c[0], (int, float)) else [r(x) for x in c]
    return {"type": geom["type"], "coordinates": r(geom["coordinates"])} if geom else None


def bbox_geom(geom):
    pts = np.vstack(_rings(geom))
    return [round(float(pts[:, 1].min()), 4), round(float(pts[:, 0].min()), 4),
            round(float(pts[:, 1].max()), 4), round(float(pts[:, 0].max()), 4)]


def _dp(pts, tol):
    if len(pts) < 3:
        return list(pts)
    simpan = [False] * len(pts)
    simpan[0] = simpan[-1] = True
    tumpuk = [(0, len(pts) - 1)]
    while tumpuk:
        a, b = tumpuk.pop()
        if b <= a + 1:
            continue
        x1, y1 = pts[a]
        x2, y2 = pts[b]
        dx, dy = x2 - x1, y2 - y1
        nn = dx * dx + dy * dy
        jauh, idx = -1.0, -1
        for i in range(a + 1, b):
            x0, y0 = pts[i]
            if nn == 0:
                d = math.hypot(x0 - x1, y0 - y1)
            else:
                t = ((x0 - x1) * dx + (y0 - y1) * dy) / nn
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                d = math.hypot(x0 - (x1 + t * dx), y0 - (y1 + t * dy))
            if d > jauh:
                jauh, idx = d, i
        if jauh > tol:
            simpan[idx] = True
            tumpuk.append((a, idx))
            tumpuk.append((idx, b))
    return [q for q, k in zip(pts, simpan) if k]


def sederhanakan_geom(geom, tol):
    if not tol or geom.get("type") not in ("Polygon", "MultiPolygon"):
        return geom

    def cincin(r):
        s = _dp(r, tol)
        if s[0] != s[-1]:
            s.append(s[0])
        # Cincin sah butuh minimal 4 titik; kalau tersisa kurang, pakai aslinya.
        return s if len(s) >= 4 else list(r)

    if geom["type"] == "Polygon":
        c = [cincin(r) for r in geom["coordinates"]]
    else:
        c = [[cincin(r) for r in poly] for poly in geom["coordinates"]]
    return {"type": geom["type"], "coordinates": c}


def batas_lokal():
    hasil, isi_berkas = {}, {}
    for kota, src in BATAS_LOKAL.items():
        path = CACHE_DIR / src.berkas
        if not path.exists():
            continue
        if src.berkas not in isi_berkas:        # satu berkas bisa dipakai banyak kota
            isi_berkas[src.berkas] = baca_json(path)
        gj = isi_berkas[src.berkas]
        if not gj or gj.get("type") != "FeatureCollection":
            print(f"Peringatan: {src.berkas} bukan FeatureCollection yang sah; dilewati.")
            continue
        # Nama di sumber resmi memakai HURUF BESAR dan spasi yang berbeda dari ejaan
        # proyek ("MUARA GEMBONG" vs "Muaragembong"). Dicocokkan tanpa spasi & huruf
        # besar supaya ejaan proyek yang dipakai, bukan ejaan sumber.
        kanon = {a.lower().replace(" ", ""): a
                 for a in list(ALIAS_KECAMATAN.get(kota, [])) + EJAAN_KECAMATAN}
        daftar = []
        for ft in gj.get("features", []):
            g = ft.get("geometry") or {}
            if g.get("type") not in ("Polygon", "MultiPolygon"):
                continue
            prop = ft.get("properties", {})
            if src.kunci_kota and str(prop.get(src.kunci_kota, "")).strip().upper() != src.nilai_kota:
                continue
            mentah = str(prop.get(src.kunci_nama, "")).strip()
            if not mentah:
                continue
            nama = kanon.get(mentah.lower().replace(" ", ""), mentah.title())
            daftar.append((nama, str(prop.get(src.kunci_id, nama)),
                           sederhanakan_geom(g, SIMPLIFIKASI_DEG)))
        if daftar:
            hasil[kota] = daftar
            peran = "pengganti" if src.ganti else "pelengkap"
            print(f"Batas {peran} {kota}: {len(daftar)} kecamatan dari {src.berkas}")
    return hasil


def ekspor_wilayah(out_dir):
    rel = daftar_relasi_admin()
    lv5 = [r for r in rel if r["level"] == 5]
    lv6 = [r for r in rel if r["level"] == 6]
    print(f"OSM: {len(lv5)} relasi level 5, {len(lv6)} relasi level 6 di BBOX")

    kota_rel = {}
    for nama in KOTA_JABODETABEK:
        cocok = [r for r in lv5 if nama_resmi(r.get("tags", {})) == nama.lower()]
        if cocok:
            kota_rel[nama] = cocok[0]
        else:
            print(f"Peringatan: relasi OSM untuk '{nama}' tidak ditemukan.")
    poly5 = poligon_nominatim([r["id"] for r in kota_rel.values()], 0.002)
    poly5h = poligon_nominatim([r["id"] for r in kota_rel.values()], 0.0005)
    poly6 = poligon_nominatim([r["id"] for r in lv6], 0.0005)

    kecamatan, geom_asli = [], {}
    for r in lv6:
        p = poly6.get(r["id"])
        if not p or not p["geojson"] or p["geojson"]["type"] not in ("Polygon", "MultiPolygon"):
            continue
        induk = next((nk for nk, rk in kota_rel.items()
                      if poly5h.get(rk["id"]) and di_dalam(poly5h[rk["id"]]["geojson"], p["lon"], p["lat"])[0]),
                     None)
        if induk is None:
            continue
        titik = titik_sampel(p["geojson"], p["lat"], p["lon"])
        if not titik:
            continue
        geom_asli[f"kec-{r['id']}"] = p["geojson"]
        kecamatan.append({"id": f"kec-{r['id']}", "nama": r["nama"].replace("Kecamatan ", ""),
                          "kota": induk, "jenis": "kecamatan", "geojson": bulatkan_geom(p["geojson"]),
                          "bbox": bbox_geom(p["geojson"]), "titik": titik})
    print(f"Kecamatan dengan batas OSM: {len(kecamatan)}")

    for kota, daftar in batas_lokal().items():
        if kota not in kota_rel:
            continue
        ganti = BATAS_LOKAL[kota].ganti
        ada = {k["nama"].lower(): k for k in kecamatan if k["kota"] == kota}
        n_tambah = n_ganti = 0
        for nama, kode, g in daftar:
            lama = ada.get(nama.lower())
            if lama is not None and not ganti:
                continue
            titik = titik_sampel(g)
            if not titik:
                continue
            baru = {"id": f"kec-bps-{kode}", "nama": nama, "kota": kota,
                    "jenis": "kecamatan", "geojson": bulatkan_geom(g),
                    "bbox": bbox_geom(g), "titik": titik}
            if lama is None:
                kecamatan.append(baru)
                n_tambah += 1
            else:                               # tukar isi di tempat: urutan & rujukan utuh
                geom_asli.pop(lama["id"], None)
                lama.clear()
                lama.update(baru)
                n_ganti += 1
            geom_asli[baru["id"]] = g
        print(f"Kecamatan {kota}: {n_tambah} ditambah, {n_ganti} diganti batas resmi")

    geom_kec = {}
    for k in kecamatan:
        if k["id"] in geom_asli:
            geom_kec.setdefault(k["kota"], []).append(geom_asli[k["id"]])

    for nama, r in kota_rel.items():
        p = poly5h.get(r["id"])
        if nama not in ALIAS_KECAMATAN or not p or not p["geojson"]:
            continue
        ada = geom_kec.get(nama, [])
        titik = titik_sampel(p["geojson"], n_maks=15 if not ada else MAKS_TITIK_PER_KECAMATAN,
                             n_grid=12, kecuali=ada)
        if len(titik) < MIN_TITIK_SISA:
            continue
        # Cincin kecamatan dipasang sebagai lubang; peta memakai aturan isian even-odd.
        lubang = [[ring] for g in ada for ring in
                  (g["coordinates"] if g["type"] == "Polygon" else [rr for poly in g["coordinates"] for rr in poly])]
        badan = [p["geojson"]["coordinates"]] if p["geojson"]["type"] == "Polygon" else p["geojson"]["coordinates"]
        geom = {"type": "MultiPolygon", "coordinates": badan + lubang}
        alias = [a for a in ALIAS_KECAMATAN.get(nama, [])
                 if a.lower() not in {k["nama"].lower() for k in kecamatan if k["kota"] == nama}]
        kecamatan.append({
            "id": f"sisa-{r['id']}", "kota": nama, "jenis": "sisa",
            "nama": nama if not ada else f"{nama} (wilayah lain)",
            "alias": alias,
            "catatan": ("Batas kecamatan di kota/kabupaten ini belum tersedia di OpenStreetMap, "
                        "sehingga risiko dihitung untuk seluruh wilayahnya." if not ada else
                        "Bagian wilayah yang batas kecamatannya belum tersedia di OpenStreetMap."
                        + (f" Mencakup: {', '.join(alias)}." if alias else "")),
            "geojson": bulatkan_geom(geom), "bbox": bbox_geom(p["geojson"]), "titik": titik})
        print(f"Wilayah sisa {nama}: {len(titik)} titik, alias {len(alias)}")

    semua = pd.DataFrame([{"kec": i, "lat": a, "lon": b}
                          for i, k in enumerate(kecamatan) for a, b in k["titik"]])
    ww = WaterwayIndex(fetch_waterways())
    geo = add_geo_features(semua, ww)
    kolom_geo = ["elevation_m", "elev_rel_500m", "elev_diff_min_500m",
                 "dist_sungai_m", "dist_kanal_m", "dist_waterway_min_m"]
    geo["sel_lat"] = (np.round(geo["lat"] / GRID_DEG) * GRID_DEG).round(2)
    geo["sel_lon"] = (np.round(geo["lon"] / GRID_DEG) * GRID_DEG).round(2)
    for k in kecamatan:
        k["titik"] = []
    for _, g in geo.iterrows():
        kecamatan[int(g["kec"])]["titik"].append({
            "lat": float(g["lat"]), "lon": float(g["lon"]),
            "sel": [float(g["sel_lat"]), float(g["sel_lon"])],
            "geo": {c: (None if pd.isna(g[c]) else round(float(g[c]), 2)) for c in kolom_geo}})

    kota = []
    for nama, r in kota_rel.items():
        anggota = [k["id"] for k in kecamatan if k["kota"] == nama]
        p = poly5.get(r["id"])
        if not anggota or not p:
            continue
        kota.append({"id": f"kota-{r['id']}", "nama": nama, "geojson": bulatkan_geom(p["geojson"], 4),
                     "bbox": bbox_geom(p["geojson"]), "kecamatan": anggota})

    data = {"dibuat": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sumber": ("© kontributor OpenStreetMap (ODbL); kecamatan DKI Jakarta dari "
                       "Pemprov DKI Jakarta, Bekasi dari portal Pemkab & Pemkot Bekasi"),
            "kota": kota, "kecamatan": sorted(kecamatan, key=lambda k: (k["kota"], k["nama"]))}
    path = Path(out_dir) / "wilayah.js"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("// Dibuat otomatis oleh: python backend/model.py ekspor - jangan diedit manual.\n"
                    f"window.WILAYAH = {json.dumps(data, ensure_ascii=False, allow_nan=False)};\n",
                    encoding="utf-8")
    n_titik = sum(len(k["titik"]) for k in kecamatan)
    print(f"Wilayah diekspor -> {path} ({path.stat().st_size / 1024:.0f} KB, {len(kota)} kota/kab, "
          f"{len(kecamatan)} kecamatan, {n_titik} titik sampel)")
    return data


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

    c = sub.add_parser("ekspor", help="tulis model & data wilayah ke frontend/data")
    c.add_argument("--model", default=str(MODEL_PATH))
    c.add_argument("--dataset", default=str(CACHE_DIR / DATASET_CSV))
    c.add_argument("--keluaran", default=str(WEB_DATA))
    c.add_argument("--hanya-model", action="store_true", help="lewati ekspor wilayah")

    args = ap.parse_args()

    if args.cmd == "latih":
        train(args.mulai, args.akhir)

    elif args.cmd == "ekspor":
        if not Path(args.model).exists():
            raise SystemExit(f"Model {args.model} belum ada. Jalankan dulu: "
                             f"python backend/model.py latih")
        ekspor_model(args.model, args.dataset, args.keluaran)
        if not args.hanya_model:
            ekspor_wilayah(args.keluaran)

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
