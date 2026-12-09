#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ekspor model MNLR + data wilayah untuk website "Siaga Banjir Jabodetabek"
=========================================================================

Dijalankan SETELAH model dilatih:
    python prediksi_banjir_jabodetabek_mnlr.py latih
    python ekspor_web_mnlr.py                      # model + wilayah -> website/data/
    python ekspor_web_mnlr.py --hanya-model        # bila hanya model yang dilatih ulang

Keluaran (file .js supaya website bisa dibuka langsung tanpa server):
    website/data/model_mnlr.js  -> window.MODEL_MNLR : parameter pipeline MNLR
                                   (median imputasi, mean/scale StandardScaler, koefisien
                                   & intercept softmax), metrik uji, contoh uji.
    website/data/wilayah.js     -> window.WILAYAH : kota/kabupaten & kecamatan Jabodetabek
                                   (batas wilayah OSM) + titik sampel per kecamatan beserta
                                   fitur geografisnya (elevasi, elevasi relatif, jarak
                                   sungai/kanal) yang dihitung dengan fungsi yang SAMA
                                   dengan saat pelatihan.

Website lalu hanya perlu mengambil cuaca terkini (Open-Meteo Forecast) dan menghitung
prediksi MNLR di browser (website/js/mnlr.js).

Sumber batas wilayah: OpenStreetMap (daftar relasi via Overpass API, poligon via
Nominatim /lookup). © kontributor OpenStreetMap, lisensi ODbL.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import GroupShuffleSplit

import prediksi_banjir_jabodetabek_mnlr as m

WEB_DATA = Path("website") / "data"
NOMINATIM_LOOKUP = "https://nominatim.openstreetmap.org/lookup"
HEADERS = {"User-Agent": "banjir-jabodetabek-web/1.0 (skrip ekspor data riset)"}

MAKS_TITIK_PER_KECAMATAN = 7     # titik sampel per kecamatan (risiko wilayah = rata-rata)
N_CONTOH_UJI = 25                # contoh uji yang ikut diekspor untuk verifikasi di browser

# Kota/kabupaten Jabodetabek, dicocokkan dengan tag `official_name` relasi OSM (admin_level 5).
# (tag `name` ambigu: "Bogor" dipakai kota & kabupaten.)
KOTA_JABODETABEK = ["Jakarta Pusat", "Jakarta Utara", "Jakarta Barat", "Jakarta Selatan",
                    "Jakarta Timur", "Kota Bogor", "Kabupaten Bogor", "Kota Depok", "Kota Tangerang",
                    "Kabupaten Tangerang", "Kota Tangerang Selatan", "Kota Bekasi", "Kabupaten Bekasi"]


# Kecamatan yang batasnya belum ada di OSM (dicek Des 2026). Wilayahnya dihitung sebagai
# "sisa" kota (poligon kota dikurangi kecamatan yang ada); nama di bawah dipakai sebagai alias
# pencarian agar tetap bisa ditemukan.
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
MIN_TITIK_SISA = 3               # wilayah sisa dibuat bila minimal sekian titik grid tak tertutup


def nama_resmi(tags):
    """official_name OSM -> bentuk baku, mis. 'Kota Administrasi Jakarta Pusat' -> 'jakarta pusat'."""
    t = (tags.get("official_name") or tags.get("name") or "").lower().strip()
    t = t.replace("kota administrasi ", "").replace("kab. ", "kabupaten ").replace("kab ", "kabupaten ")
    return t.replace("tangeran selatan", "tangerang selatan")      # salah ketik di data OSM


# --------------------------------------------------------------------------- #
# 1) MODEL
# --------------------------------------------------------------------------- #
def parameter_pipeline(bundle):
    """Ambil semua angka yang dibutuhkan untuk mereproduksi pipeline MNLR:
    prep (clip>=0 kolom log) -> SimpleImputer(median) -> [log1p] -> StandardScaler -> softmax."""
    pipe = bundle["pipeline"]
    ct, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    kolom, is_log, median, mean, scale = [], [], [], [], []
    for name, sub, cols in ct.transformers_:
        if name not in ("log", "oth") or len(cols) == 0 or isinstance(sub, str):
            continue
        imp, sc = sub.named_steps["imp"], sub.named_steps["sc"]
        stats = np.asarray(imp.statistics_, dtype=float)
        # SimpleImputer membuang kolom yang seluruhnya NaN saat fit (keep_empty_features=False)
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
        # biner: softmax([0, w·z+b]) == sigmoid(w·z+b) == predict_proba sklearn
        coef = np.vstack([np.zeros_like(coef[0]), coef[0]])
        intercept = np.array([0.0, intercept[0]])
    if coef.shape != (len(classes), len(kolom)):
        raise RuntimeError(f"Bentuk koefisien {coef.shape} tidak sesuai ({len(classes)}, {len(kolom)}).")
    return {"kolom": kolom, "log": is_log, "median": median, "mean": mean, "scale": scale,
            "kelas": classes, "coef": coef.tolist(), "intercept": intercept.tolist()}


def proba_dari_parameter(p, X):
    """Re-implementasi numpy dari pipeline (identik dengan yang dijalankan di browser)."""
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
    full = np.zeros((len(X), m.N_CLASS))
    full[:, p["kelas"]] = sub
    return full


def metrik_uji(bundle, dataset_csv):
    """Hitung ulang metrik data uji dengan split yang sama persis seperti train()."""
    if not Path(dataset_csv).exists():
        return None, None
    data = m.baca_dataset(dataset_csv)
    features, log_cols = bundle["features"], bundle["log_cols"]
    X = m.prep(data[features], log_cols)
    y = data["kelas"].to_numpy()
    groups = data["time_utc"].dt.date.astype(str)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=m.SEED).split(X, y, groups))
    proba = m.proba_full(bundle["pipeline"], X.iloc[te])
    r = m.evaluate_metrics(y[te], proba, y[tr])
    t = data["time_utc"]
    info = {**{k: round(v, 4) for k, v in r.items()},
            "n_latih": int(len(tr)), "n_uji": int(len(te)),
            "n_laporan_banjir": int((data["flood_depth_cm"] > 0).sum()),
            "periode_mulai": str(t.min().date()), "periode_akhir": str(t.max().date()),
            "sebaran_kelas": [int((y == k).sum()) for k in range(m.N_CLASS)]}
    contoh = data.iloc[te].sample(min(N_CONTOH_UJI, len(te)), random_state=m.SEED)
    return info, contoh


def ekspor_model(model_path, dataset_csv, out_dir):
    bundle = joblib.load(model_path)
    p = parameter_pipeline(bundle)
    metrik, contoh = metrik_uji(bundle, dataset_csv)

    # Verifikasi: re-implementasi harus identik dengan sklearn
    if contoh is not None:
        X = contoh[bundle["features"]]
        ref = m.proba_full(bundle["pipeline"], m.prep(X, bundle["log_cols"]))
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
        "nama_kelas": m.CLASS_NAMES,
        "batas_kelas_cm": m.CLASS_EDGES,
        "kedalaman_kelas": [round(float(v), 2) for v in bundle["class_depth"]],
        "grid_cuaca_derajat": m.GRID_DEG,
        **p,
        "faktor_utama": [{"fitur": p["kolom"][i], "bobot": round(float(rata_coef[i]), 4)} for i in urut[:8]],
        "metrik": metrik,
        "contoh_uji": uji,
    }
    path = Path(out_dir) / "model_mnlr.js"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("// Dibuat otomatis oleh ekspor_web_mnlr.py - jangan diedit manual.\n"
                    f"window.MODEL_MNLR = {json.dumps(model, ensure_ascii=False, allow_nan=False)};\n",
                    encoding="utf-8")
    print(f"Model diekspor -> {path} ({path.stat().st_size / 1024:.0f} KB, {len(p['kolom'])} fitur, "
          f"kelas {p['kelas']})")
    return model


# --------------------------------------------------------------------------- #
# 2) WILAYAH (batas OSM + titik sampel + fitur geografis)
# --------------------------------------------------------------------------- #
def daftar_relasi_admin():
    """Relasi batas administrasi level 5 (kota/kabupaten) & 6 (kecamatan) di BBOX."""
    path = m.CACHE_DIR / "osm_admin_relasi.json"
    if path.exists():
        tersimpan = m.baca_json(path)
        if tersimpan is not None:
            return tersimpan
    s, w, n, e = m.BBOX
    q = (f'[out:json][timeout:180];rel["boundary"="administrative"]["admin_level"~"^(5|6)$"]'
         f'({s},{w},{n},{e});out tags;')
    js = None
    for url in m.OVERPASS_URLS:
        try:
            js = m.http_json(url, method="POST", data={"data": q}, timeout=240)
            break
        except m.APIError as ex:
            print(f"Overpass {url} gagal: {ex}")
    if js is None:
        raise RuntimeError("Semua server Overpass gagal; coba lagi beberapa menit lagi.")
    rel = [{"id": el["id"], "level": int(el["tags"]["admin_level"]),
            "nama": el["tags"].get("name:id") or el["tags"].get("name", ""), "tags": el["tags"]}
           for el in js.get("elements", []) if el.get("type") == "relation" and "tags" in el]
    m.tulis_json(path, rel, ensure_ascii=False)
    return rel


def poligon_nominatim(ids, threshold):
    """Poligon GeoJSON (disederhanakan) untuk relasi OSM, maks 50 id per request, 1 req/detik."""
    path = m.CACHE_DIR / f"osm_poligon_{threshold}.json"
    cache = (m.baca_json(path) or {}) if path.exists() else {}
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
        m.tulis_json(path, cache)                                # simpan progres tiap batch
        time.sleep(1.1)                                            # kebijakan Nominatim: 1 req/detik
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
    """Point-in-polygon (aturan even-odd, mendukung lubang & MultiPolygon). Vektor."""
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
    """Titik pusat + titik grid di dalam poligon (dipilih menyebar), dibatasi BBOX model.
    `kecuali`: daftar geometri yang titiknya tidak boleh dipakai (untuk wilayah sisa)."""
    s, w, n, e = m.BBOX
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
    while kandidat and len(pilih) < n_maks:                       # farthest-point sampling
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
    poly5 = poligon_nominatim([r["id"] for r in kota_rel.values()], 0.002)        # garis batas kota
    poly5h = poligon_nominatim([r["id"] for r in kota_rel.values()], 0.0005)      # untuk wilayah sisa
    poly6 = poligon_nominatim([r["id"] for r in lv6], 0.0005)

    kecamatan, geom_kec = [], {}
    for r in lv6:
        p = poly6.get(r["id"])
        if not p or not p["geojson"] or p["geojson"]["type"] not in ("Polygon", "MultiPolygon"):
            continue
        induk = next((nk for nk, rk in kota_rel.items()
                      if poly5h.get(rk["id"]) and di_dalam(poly5h[rk["id"]]["geojson"], p["lon"], p["lat"])[0]),
                     None)
        if induk is None:
            continue                                         # di luar Jabodetabek (mis. Kep. Seribu)
        titik = titik_sampel(p["geojson"], p["lat"], p["lon"])
        if not titik:
            continue
        geom_kec.setdefault(induk, []).append(p["geojson"])
        kecamatan.append({"id": f"kec-{r['id']}", "nama": r["nama"].replace("Kecamatan ", ""),
                          "kota": induk, "jenis": "kecamatan", "geojson": bulatkan_geom(p["geojson"]),
                          "bbox": bbox_geom(p["geojson"]), "titik": titik})
    print(f"Kecamatan dengan batas OSM: {len(kecamatan)}")

    # Wilayah sisa: bagian kota yang tidak tertutup poligon kecamatan (batas belum ada di OSM)
    # Hanya kota yang memang diketahui kekurangan batas kecamatan: sisa di kota lain biasanya
    # hanya laut (poligon Jakarta Utara mencakup perairan) atau celah penyederhanaan poligon.
    for nama, r in kota_rel.items():
        p = poly5h.get(r["id"])
        if nama not in ALIAS_KECAMATAN or not p or not p["geojson"]:
            continue
        ada = geom_kec.get(nama, [])
        titik = titik_sampel(p["geojson"], n_maks=15 if not ada else MAKS_TITIK_PER_KECAMATAN,
                             n_grid=12, kecuali=ada)
        if len(titik) < MIN_TITIK_SISA:
            continue
        # poligon kota + cincin kecamatan sebagai lubang (aturan even-odd di peta)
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

    # Fitur geografis dengan fungsi yang sama seperti saat pelatihan
    semua = pd.DataFrame([{"kec": i, "lat": a, "lon": b}
                          for i, k in enumerate(kecamatan) for a, b in k["titik"]])
    ww = m.WaterwayIndex(m.fetch_waterways())
    geo = m.add_geo_features(semua, ww)
    kolom_geo = ["elevation_m", "elev_rel_500m", "elev_diff_min_500m",
                 "dist_sungai_m", "dist_kanal_m", "dist_waterway_min_m"]
    geo["sel_lat"] = (np.round(geo["lat"] / m.GRID_DEG) * m.GRID_DEG).round(2)
    geo["sel_lon"] = (np.round(geo["lon"] / m.GRID_DEG) * m.GRID_DEG).round(2)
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
            "sumber": "Batas wilayah © kontributor OpenStreetMap (ODbL)",
            "kota": kota, "kecamatan": sorted(kecamatan, key=lambda k: (k["kota"], k["nama"]))}
    path = Path(out_dir) / "wilayah.js"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("// Dibuat otomatis oleh ekspor_web_mnlr.py - jangan diedit manual.\n"
                    f"window.WILAYAH = {json.dumps(data, ensure_ascii=False, allow_nan=False)};\n",
                    encoding="utf-8")
    n_titik = sum(len(k["titik"]) for k in kecamatan)
    print(f"Wilayah diekspor -> {path} ({path.stat().st_size / 1024:.0f} KB, {len(kota)} kota/kab, "
          f"{len(kecamatan)} kecamatan, {n_titik} titik sampel)")
    return data


def main():
    ap = argparse.ArgumentParser(description="Ekspor model MNLR & data wilayah ke website")
    ap.add_argument("--model", default=str(m.MODEL_PATH))
    ap.add_argument("--dataset", default=str(m.CACHE_DIR / "dataset_fitur_mnlr.csv"))
    ap.add_argument("--keluaran", default=str(WEB_DATA))
    ap.add_argument("--hanya-model", action="store_true", help="lewati ekspor wilayah")
    args = ap.parse_args()
    if not Path(args.model).exists():
        raise SystemExit(f"Model {args.model} belum ada. Jalankan dulu: "
                         f"python prediksi_banjir_jabodetabek_mnlr.py latih")
    ekspor_model(args.model, args.dataset, args.keluaran)
    if not args.hanya_model:
        ekspor_wilayah(args.keluaran)


if __name__ == "__main__":
    main()
