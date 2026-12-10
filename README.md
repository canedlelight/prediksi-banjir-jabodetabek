# Prediksi Banjir Jabodetabek — Multinomial Logistic Regression

Model klasifikasi yang memperkirakan **kelas kedalaman banjir** di wilayah Jabodetabek dari
data cuaca per jam, bentuk permukaan tanah, dan jarak ke sungai/kanal — lengkap dengan
peta interaktif yang menjalankan model itu langsung di dalam peramban.

Dibangun dari data terbuka: laporan banjir warga ([PetaBencana.id](https://petabencana.id)),
cuaca historis ([Open-Meteo](https://open-meteo.com)), dan geometri sungai serta batas wilayah
([OpenStreetMap](https://www.openstreetmap.org)). Tidak memerlukan kunci API.

---

## Isi singkat

| | |
|---|---|
| Wilayah | Jabodetabek, kotak −6,75 s/d −5,95 LU · 106,40 s/d 107,25 BT |
| Periode data latih | 2024-01-01 s/d 2024-12-31 |
| Jumlah sampel | 15.306 (7.653 laporan banjir + 7.653 sampel non-banjir) |
| Jumlah fitur | 27 |
| Algoritme | Multinomial Logistic Regression (softmax, solver `lbfgs`) |
| Kelas keluaran | 5 kelas kedalaman |
| Pengujian | 79 unit test, termasuk uji kesetaraan model Python ↔ JavaScript |

### Kelas kedalaman

| Kelas | Nama | Kedalaman |
|---|---|---|
| 0 | Aman / tidak banjir | < 5 cm |
| 1 | Rendah (genangan) | 5 – 29 cm |
| 2 | Sedang | 30 – 69 cm |
| 3 | Tinggi | 70 – 149 cm |
| 4 | Sangat tinggi | ≥ 150 cm |

---

## Hasil dan batasannya

Bagian ini ditulis apa adanya, termasuk hal-hal yang **belum** berhasil.

### Yang berhasil

Pada pembagian data acak per hari (80:20), model mengalahkan baseline pada ketiga metrik:

| Metrik | Model | Baseline | |
|---|---|---|---|
| Log Loss (kecil lebih baik) | **1,046** | 1,208 | ✓ |
| QWK (1 = sempurna) | **0,311** | 0,000 | ✓ |
| MCC (1 = sempurna) | **0,236** | 0,000 | ✓ |

Sebagai pembeda **banjir vs aman** (biner), model benar-benar berguna:
**ROC-AUC 0,786** dan **PR-AUC 0,716** (tebakan acak 0,420). Kalibrasinya memadai
(Brier 0,189, ECE 0,069), jadi skor potensi banjir layak dibaca sebagai peringkat risiko.

Uji label diacak menghasilkan QWK dan MCC ±0,000 — **tidak ada kebocoran data.**

### Yang belum berhasil

Model ini **belum bisa menebak kedalaman**, dan tidak boleh dipakai untuk itu:

| Kelas | n uji | Recall (acak) | Recall (kronologis) |
|---|---|---|---|
| Aman | 1.599 | 0,855 | 0,937 |
| Rendah | 119 | 0,008 | 0,052 |
| Sedang | 509 | 0,399 | 0,107 |
| Tinggi | 422 | 0,104 | **0,000** |
| Sangat tinggi | 110 | **0,000** | **0,000** |

Kelas "Sangat tinggi" **tidak pernah sekali pun diprediksi.** Dari 422 kejadian "Tinggi"
yang sebenarnya, 219 diprediksi "Aman". Model praktis hanya memakai dua dari lima kelas.

Lebih penting lagi, pada **uji kronologis** (latih pada bulan-bulan awal, uji pada
bulan-bulan akhir, dengan jeda 21 hari) Log Loss justru **1,216 — lebih buruk dari
baseline 1,192**, dan QWK runtuh dari 0,311 ke 0,092. Artinya model lebih baik
"mengenali pola yang sudah pernah dilihat" daripada memprediksi periode baru.

**Dugaan penyebabnya:** data hanya satu tahun, sehingga kelas kedalaman besar terlalu
jarang untuk dipelajari (110 sampel dari 15.306). Melatih dengan rentang 2020–2024
menggandakan data menjadi 32.548 sampel dan merupakan langkah perbaikan berikutnya
yang paling masuk akal.

### Dua hal yang wajib diingat saat membaca angka di atas

1. **Sampel non-banjir dibuat otomatis**, bukan diamati di lapangan: lokasi yang sama
   dengan laporan banjir, waktu digeser 5–20 hari, dan dipastikan tidak ada laporan
   banjir di sekitarnya (±2 km, ±48 jam). Jadi angka-angka ini bukan akurasi lapangan.
2. **Laporan PetaBencana bersifat sukarela.** Daerah dengan banyak pelapor akan tampak
   lebih sering banjir daripada daerah yang sama-sama terdampak tapi sepi pelapor.

---

## Menjalankan

### Persiapan

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux/macOS
pip install -r requirements.txt
```

### Tanpa jaringan sama sekali

Repositori ini menyertakan `cache_banjir/dataset_fitur_mnlr.csv` (data latih siap pakai)
dan `model_banjir_mnlr.joblib` (model terlatih), sehingga perintah berikut langsung jalan
tanpa memanggil API apa pun:

```bash
# Laporan akurasi 6 skema (A: acak, B: k-fold, C: kronologis, D: biner, E: kalibrasi, F: label diacak)
python backend/periksa_akurasi.py

# Seluruh 79 unit test, termasuk kesetaraan Python <-> JavaScript
cd backend && python -m unittest periksa -v
```

Prediksi satu titik dan waktu:

```bash
python backend/model.py prediksi --lat -6.17 --lon 106.83 --waktu "2024-02-15 06:00"
```

Semua path dijangkarkan ke akar repositori, jadi perintah di atas bekerja dari folder mana
pun tanpa memindahkan `cache_banjir/`.

### Melatih ulang (memerlukan jaringan)

```bash
python backend/model.py latih --mulai 2024-01-01 --akhir 2024-12-31
```

Cache cuaca mentah (`cache_banjir/wx_*.json`) **tidak** disertakan di repositori, jadi
pelatihan dari nol perlu mengunduh ulang +-1.100 respons Open-Meteo Archive. Dengan cache
yang sudah hangat, pelatihan selesai dalam **sekitar 1 menit**; dari nol, lihat catatan
kuota di bawah karena endpoint elevasi yang menjadi penentu lamanya.

### Peta interaktif

```bash
python backend/model.py ekspor      # menulis frontend/data/model_mnlr.js & wilayah.js
cd frontend
python -m http.server 8000          # lalu buka http://localhost:8000
```

Subperintah `ekspor` menuliskan koefisien model dan statistik penskalaan ke dalam berkas
JavaScript. Peta lalu menghitung prediksinya **sendiri di peramban** — tanpa server model,
tanpa backend yang harus hidup. Kesetaraannya dengan scikit-learn diverifikasi setiap kali
diekspor dan saat ini selisih maksimumnya **0,0** (bukan sekadar mendekati nol).

---

## Catatan kuota API

Open-Meteo gratis tanpa kunci API, tetapi membatasi jumlah request dengan **tiga tingkat
sekaligus**: per menit, per jam, dan per hari. Batas ini dihitung **terpisah untuk setiap
endpoint**, jadi endpoint elevasi bisa tertolak sementara endpoint arsip cuaca masih
melayani. Batas harian pulih pukul **00:00 UTC (07:00 WIB)**, batas per jam pulih di awal
setiap jam UTC.

Skrip ini sudah menangani ketiganya:

- **Batas per jam** → skrip menunggu sendiri sampai jam berikutnya (maksimum 3 kali) lalu
  melanjutkan. Tidak perlu ditunggui.
- **Batas harian** → berhenti segera dengan pesan yang jelas, karena menunggu tidak akan
  menolong hari itu.
- Semua respons ditulis ke cache secara **atomik** (lewat berkas sementara lalu
  `Path.replace`), sehingga proses yang terputus di tengah tidak merusak cache dan
  pekerjaan yang sudah selesai tidak perlu diulang.

Koordinat elevasi dibulatkan ke 3 desimal (`ELEV_ROUND`). Data elevasi Open-Meteo berasal
dari DEM beresolusi ~90 m, jadi 3 desimal (~110 m) sepadan dengan ketelitian datanya dan
menghemat ~2,4× request. Setel ke 4 bila menginginkan presisi penuh dan kuota mencukupi.

---

## Struktur berkas

```
backend/model.py              Model: pengambilan data, fitur, pelatihan, prediksi, ekspor web
backend/periksa_akurasi.py    Laporan akurasi 6 skema pengujian
backend/periksa.py            79 unit test, termasuk kesetaraan Python <-> JavaScript

frontend/index.html           Peta Leaflet
frontend/js/mnlr.js           Reimplementasi model di peramban
frontend/js/app.js            Antarmuka peta, pencarian, tabel peringkat
frontend/data/                Dihasilkan oleh "backend/model.py ekspor"
frontend/vendor/leaflet/      Pustaka peta Leaflet 1.9.4

cache_banjir/                 Cache API (sebagian besar diabaikan git -- lihat .gitignore)
model_banjir_mnlr.joblib      Model terlatih
```

Backend dan frontend terhubung hanya melalui dua berkas yang dihasilkan di
`frontend/data/`: `model_mnlr.js` (`window.MODEL_MNLR`) dan `wilayah.js`
(`window.WILAYAH`). Tidak ada API yang perlu dijalankan; cuaca terkini diambil sendiri
oleh peramban dari Open-Meteo.

### Fitur yang dipakai (27)

- **Hujan** — curah 1 jam; akumulasi 3/6/12/24/48/72 jam; maksimum 6 dan 24 jam
- **Atmosfer** — kelembapan 2 m dan rata-ratanya 24 jam; tekanan permukaan dan perubahannya 6 dan 24 jam
- **Tanah** — kelembapan tanah dan limpasan, masing-masing diagregasi 24 dan 72 jam
- **Bentuk lahan** — elevasi; elevasi relatif terhadap 4 titik sekitar (±500 m); selisih terhadap titik terendah di sekitarnya
- **Air permukaan** — jarak ke sungai, ke kanal, dan ke keduanya (indeks KD-tree atas geometri OSM)
- **Waktu** — jam dan bulan sebagai sin/cos (siklik, agar cocok untuk model linear)

Fitur paling berpengaruh (rata-rata |koefisien|) adalah **kelembapan tanah 0–7 cm
rata-rata 72 jam** (0,604) — masuk akal secara fisik: tanah yang sudah jenuh tidak lagi
mampu menyerap hujan berikutnya.

---

## Lisensi dan atribusi data

Periksa ketentuan masing-masing sumber sebelum memakai ulang datanya:

- **PetaBencana.id** — laporan banjir warga
- **Open-Meteo** — cuaca historis (ERA5-Land) dan elevasi (CC BY 4.0)
- **OpenStreetMap** — sungai, kanal, dan batas wilayah (ODbL), melalui Overpass dan Nominatim

> **Peringatan.** Proyek ini dibuat untuk belajar dan bereksperimen. Jangan dipakai sebagai
> dasar keputusan keselamatan atau peringatan dini. Untuk informasi banjir resmi, rujuk
> BNPB, BPBD setempat, dan BMKG.
