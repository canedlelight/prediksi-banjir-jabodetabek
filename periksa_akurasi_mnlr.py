#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pemeriksaan akurasi model MNLR banjir Jabodetabek
=================================================

Dijalankan SETELAH `python prediksi_banjir_jabodetabek_mnlr.py latih` (yang menghasilkan
cache_banjir/dataset_fitur_mnlr.csv). Skrip ini melatih ulang model pada beberapa skema
pembagian data dan melaporkan Log Loss, QWK, dan MCC untuk masing-masing:

  A. Split 80:20 acak per hari      -> sama dengan yang dipakai saat pelatihan
  B. Cross-validation 5-fold per hari -> rata-rata ± simpangan baku (stabilitas hasil)
  C. Split kronologis 80:20 (+ jeda 21 hari) -> uji paling jujur: memprediksi "masa depan"
  D. Banjir vs aman (biner)         -> recall/precision pada berbagai ambang, ROC-AUC, PR-AUC
  E. Kalibrasi probabilitas         -> apakah "30%" benar-benar ≈ 30% kejadian
  F. Uji label diacak (sanity check) -> harus ≈ 0; bila tinggi, curigai kebocoran data / bug

Pemakaian:
    python periksa_akurasi_mnlr.py
    python periksa_akurasi_mnlr.py --data cache_banjir/dataset_fitur_mnlr.csv --kfold 5
Atau dari Python / Colab:
    import periksa_akurasi_mnlr as pa
    import prediksi_banjir_jabodetabek_mnlr as m
    hasil = pa.run_checks(m.baca_dataset(".../dataset_fitur_mnlr.csv"))
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import prediksi_banjir_jabodetabek_mnlr as m

METRICS = ("log_loss", "qwk", "mcc")
GAP_DAYS = 21          # jeda antara data latih & uji pada split kronologis (negatif dibuat ±5-20 hari dari kejadian)


# --------------------------------------------------------------------------- #
# Pembantu
# --------------------------------------------------------------------------- #
def feature_columns(df):
    return [c for c in df.columns if c not in m.META_COLS]


def day_groups(df):
    return df["time_utc"].dt.date.astype(str).to_numpy()


def fit_predict(train_df, test_df, features, shuffle_labels=False, seed=m.SEED):
    """Latih pipeline MNLR pada train_df, kembalikan probabilitas 5 kelas untuk test_df."""
    pipe, log_cols, _ = m.build_pipeline(features)
    y_tr = train_df["kelas"].to_numpy()
    y_fit = np.random.default_rng(seed).permutation(y_tr) if shuffle_labels else y_tr
    if len(np.unique(y_fit)) < 2:
        raise ValueError("Data latih hanya memuat satu kelas.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # peringatan konvergensi/kelas langka
        pipe.fit(m.prep(train_df[features], log_cols), y_fit)
    proba = m.proba_full(pipe, m.prep(test_df[features], log_cols))
    return proba, y_tr


def score(train_df, test_df, features, **kw):
    proba, y_tr = fit_predict(train_df, test_df, features, **kw)
    y_te = test_df["kelas"].to_numpy()
    return m.evaluate_metrics(y_te, proba, y_tr), proba, y_te


def beats_baseline(r):
    return {"log_loss": r["log_loss"] < r["baseline_log_loss"],
            "qwk": r["qwk"] > r["baseline_qwk"],
            "mcc": r["mcc"] > r["baseline_mcc"]}


def split_group(df, seed=m.SEED):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                  .split(df, groups=day_groups(df)))
    return tr, te


def split_temporal(df, frac=0.8, gap_days=GAP_DAYS):
    """Latih pada periode awal, uji pada periode akhir; beri jeda agar tak ada tumpang-tindih."""
    day = df["time_utc"].dt.floor("D")
    days = np.sort(day.unique())
    cutoff = days[min(int(len(days) * frac), len(days) - 1)]
    tr = np.where(day < cutoff - pd.Timedelta(days=gap_days))[0]
    te = np.where(day >= cutoff)[0]
    return tr, te


# --------------------------------------------------------------------------- #
# Pemeriksaan
# --------------------------------------------------------------------------- #
def check_group_split(df, features):
    tr, te = split_group(df)
    res, proba, y_te = score(df.iloc[tr], df.iloc[te], features)
    return {"n_train": len(tr), "n_test": len(te), **res}, proba, y_te


def check_kfold(df, features, k=5):
    groups = day_groups(df)
    k = max(2, min(k, len(np.unique(groups))))
    rows = []
    for tr, te in GroupKFold(n_splits=k).split(df, groups=groups):
        try:
            res, _, _ = score(df.iloc[tr], df.iloc[te], features)
            rows.append(res)
        except ValueError:
            continue
    if not rows:
        return {}
    t = pd.DataFrame(rows)
    out = {"folds": len(rows)}
    for c in METRICS:
        out[f"{c}_mean"], out[f"{c}_std"] = float(t[c].mean()), float(t[c].std(ddof=0))
        out[f"baseline_{c}_mean"] = float(t[f"baseline_{c}"].mean())
    return out


def check_temporal(df, features):
    tr, te = split_temporal(df)
    if len(tr) == 0 or len(te) == 0:
        return {}
    try:
        res, _, _ = score(df.iloc[tr], df.iloc[te], features)
    except ValueError:
        return {}
    return {"n_train": len(tr), "n_test": len(te),
            "train_hingga": str(df.iloc[tr]["time_utc"].max().date()),
            "uji_mulai": str(df.iloc[te]["time_utc"].min().date()), **res}


def check_binary(y_te, proba, thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
    """Banjir (kelas >= 1, yaitu >= 5 cm) vs aman, memakai skor potensi_banjir = 1 - P(Aman)."""
    t_bin = (y_te >= 1).astype(int)
    p = 1.0 - proba[:, 0]
    out = {"n_banjir": int(t_bin.sum()), "n_aman": int((1 - t_bin).sum())}
    if 0 < t_bin.sum() < len(t_bin):
        out["roc_auc"] = float(roc_auc_score(t_bin, p))
        out["pr_auc"] = float(average_precision_score(t_bin, p))
        out["pr_auc_baseline"] = float(t_bin.mean())     # PR-AUC tebakan acak = proporsi positif
    rows = []
    for thr in thresholds:
        pred = p >= thr
        tp, fp = int((pred & (t_bin == 1)).sum()), int((pred & (t_bin == 0)).sum())
        fn, tn = int((~pred & (t_bin == 1)).sum()), int((~pred & (t_bin == 0)).sum())
        rows.append({"ambang": thr,
                     "recall": tp / (tp + fn) if tp + fn else np.nan,
                     "precision": tp / (tp + fp) if tp + fp else np.nan,
                     "alarm_palsu": fp / (fp + tn) if fp + tn else np.nan})
    out["ambang"] = rows
    return out


def check_calibration(y_te, proba, bins=10):
    """Kalibrasi skor potensi_banjir: rata-rata prediksi vs frekuensi banjir aktual per bin."""
    t_bin = (y_te >= 1).astype(int)
    p = 1.0 - proba[:, 0]
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        mask = idx == b
        if not mask.any():
            continue
        pm, ob = float(p[mask].mean()), float(t_bin[mask].mean())
        ece += mask.mean() * abs(pm - ob)
        rows.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(mask.sum()),
                     "prediksi_rata2": pm, "frekuensi_aktual": ob})
    return {"brier": float(brier_score_loss(t_bin, p)), "ece": float(ece), "bins": rows}


def check_shuffled_labels(df, features, n_rep=3):
    """Latih dengan label diacak, uji pada label asli -> QWK/MCC seharusnya ≈ 0."""
    tr, te = split_group(df)
    q, c = [], []
    for i in range(n_rep):
        res, _, _ = score(df.iloc[tr], df.iloc[te], features, shuffle_labels=True, seed=100 + i)
        q.append(res["qwk"])
        c.append(res["mcc"])
    return {"qwk_mean": float(np.mean(q)), "mcc_mean": float(np.mean(c)),
            "qwk_max_abs": float(np.max(np.abs(q))), "mcc_max_abs": float(np.max(np.abs(c)))}


# --------------------------------------------------------------------------- #
# Orkestrasi + laporan
# --------------------------------------------------------------------------- #
def run_checks(df, kfold=5, verbose=True):
    df = df.copy()
    if "kelas" not in df.columns:
        df["kelas"] = m.depth_to_class(df["flood_depth_cm"])
    df = df.dropna(subset=["time_utc"]).reset_index(drop=True)
    features = feature_columns(df)

    results = {"n_sampel": len(df), "n_fitur": len(features),
               "sebaran_kelas": {m.CLASS_NAMES[k]: int((df["kelas"] == k).sum()) for k in range(m.N_CLASS)}}
    results["A_split_acak_per_hari"], proba, y_te = check_group_split(df, features)
    results["B_kfold_per_hari"] = check_kfold(df, features, kfold)
    results["C_split_kronologis"] = check_temporal(df, features)
    results["D_biner_banjir_vs_aman"] = check_binary(y_te, proba)
    results["E_kalibrasi"] = check_calibration(y_te, proba)
    results["F_label_diacak"] = check_shuffled_labels(df, features)

    if verbose:
        print_report(results)
    return results


def _fmt_row(name, r):
    b = beats_baseline(r)
    ok = lambda k: "✓" if b[k] else "✗"
    print(f"{name:<24}{r['log_loss']:>8.3f} ({r['baseline_log_loss']:.3f}) {ok('log_loss')}"
          f"{r['qwk']:>9.3f} ({r['baseline_qwk']:.3f}) {ok('qwk')}"
          f"{r['mcc']:>8.3f} ({r['baseline_mcc']:.3f}) {ok('mcc')}")


def print_report(R):
    line = "=" * 78
    print(f"\n{line}\nPEMERIKSAAN AKURASI MODEL MNLR\n{line}")
    print(f"Sampel: {R['n_sampel']} | Fitur: {R['n_fitur']}")
    for k, v in R["sebaran_kelas"].items():
        print(f"  {k:<22}{v:>7}")

    print(f"\nRINGKASAN METRIK (nilai model, baseline dalam kurung; ✓ = lebih baik dari baseline)")
    print(f"{'skema':<24}{'Log Loss':>20}{'QWK':>20}{'MCC':>20}")
    _fmt_row("A. split acak/hari", R["A_split_acak_per_hari"])
    B = R["B_kfold_per_hari"]
    if B:
        print(f"{'B. k-fold (' + str(B['folds']) + ' lipatan)':<24}"
              f"{B['log_loss_mean']:>8.3f} ±{B['log_loss_std']:.3f}       "
              f"{B['qwk_mean']:>8.3f} ±{B['qwk_std']:.3f}       "
              f"{B['mcc_mean']:>8.3f} ±{B['mcc_std']:.3f}")
    C = R["C_split_kronologis"]
    if C:
        _fmt_row("C. kronologis", C)
        print(f"   latih s/d {C['train_hingga']}  |  uji mulai {C['uji_mulai']}  "
              f"(n latih {C['n_train']}, n uji {C['n_test']})")
    else:
        print("C. kronologis          (data tidak cukup)")

    D = R["D_biner_banjir_vs_aman"]
    print(f"\nBANJIR vs AMAN (biner) -- uji: {D['n_banjir']} banjir, {D['n_aman']} aman")
    if "roc_auc" in D:
        print(f"  ROC-AUC {D['roc_auc']:.3f} (acak = 0.5) | PR-AUC {D['pr_auc']:.3f} "
              f"(acak = {D['pr_auc_baseline']:.3f})")
    print(f"  {'ambang':>7}{'recall':>9}{'precision':>11}{'alarm palsu':>13}")
    for r in D["ambang"]:
        f = lambda x: f"{x:.3f}" if pd.notna(x) else "  -  "
        print(f"  {r['ambang']:>7.1f}{f(r['recall']):>9}{f(r['precision']):>11}{f(r['alarm_palsu']):>13}")

    E = R["E_kalibrasi"]
    print(f"\nKALIBRASI skor potensi_banjir | Brier {E['brier']:.3f} | ECE {E['ece']:.3f} (0 = sempurna)")
    print(f"  {'bin':<10}{'n':>6}{'prediksi':>10}{'aktual':>9}")
    for r in E["bins"]:
        print(f"  {r['bin']:<10}{r['n']:>6}{r['prediksi_rata2']:>10.3f}{r['frekuensi_aktual']:>9.3f}")

    F = R["F_label_diacak"]
    print(f"\nUJI LABEL DIACAK (sanity check) | QWK {F['qwk_mean']:+.3f} | MCC {F['mcc_mean']:+.3f}"
          f"  (diharapkan ≈ 0)")

    print(f"\n{'-' * 78}\nCATATAN OTOMATIS")
    notes = []
    A = R["A_split_acak_per_hari"]
    if not all(beats_baseline(A).values()):
        notes.append("Skema A belum mengalahkan baseline pada semua metrik -> fitur belum cukup informatif "
                     "atau data terlalu sedikit.")
    if C and A["qwk"] > 0 and C["qwk"] < 0.6 * A["qwk"]:
        notes.append("QWK kronologis jauh di bawah split acak -> model lebih bagus 'mengenali pola yang sudah "
                     "pernah dilihat' daripada memprediksi periode baru; waspadai optimisme skema A.")
    if F["qwk_max_abs"] > 0.15 or F["mcc_max_abs"] > 0.15:
        notes.append("Uji label diacak tidak ≈ 0 -> kemungkinan ada kebocoran data atau bug pada pipeline.")
    if E["ece"] > 0.1:
        notes.append("Kalibrasi kurang baik (ECE > 0.1) -> jangan baca potensi_banjir sebagai peluang literal; "
                     "gunakan sebagai skor peringkat.")
    notes = notes or ["Tidak ada peringatan otomatis. Tetap bandingkan angka dengan kebutuhan Anda "
                      "(mis. recall minimum untuk peringatan dini)."]
    for n in notes:
        print(" •", n)
    print("Sampel non-banjir dibuat otomatis (NEG_RATIO), sehingga angka bukan akurasi di lapangan.")


def main():
    ap = argparse.ArgumentParser(description="Periksa akurasi model MNLR banjir Jabodetabek")
    ap.add_argument("--data", default=str(m.CACHE_DIR / "dataset_fitur_mnlr.csv"))
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--out", default=str(m.CACHE_DIR / "laporan_akurasi_mnlr.json"))
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"File {args.data} tidak ada. Jalankan dulu: "
                         f"python prediksi_banjir_jabodetabek_mnlr.py latih")
    df = m.baca_dataset(args.data)
    results = run_checks(df, kfold=args.kfold)
    Path(args.out).write_text(json.dumps(results, indent=2, default=float, ensure_ascii=False))
    print(f"\nLaporan JSON disimpan: {args.out}")


if __name__ == "__main__":
    main()
