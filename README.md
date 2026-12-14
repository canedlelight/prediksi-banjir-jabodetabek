# Prediksi Banjir Jabodetabek — Multinomial Logistic Regression

Model klasifikasi yang memperkirakan **potensi banjir** per kecamatan di Jabodetabek dari
data cuaca per jam, bentuk permukaan tanah, dan jarak ke sungai/kanal — lengkap dengan
peta interaktif yang menjalankan model itu langsung di dalam peramban.

Model mengeluarkan lima kelas kedalaman, tetapi pengujian menunjukkan kemampuan nyatanya
ada pada keputusan **banjir/tidak banjir**; lihat
[Lima kelas itu, pada praktiknya, satu keputusan biner](#lima-kelas-itu-pada-praktiknya-satu-keputusan-biner).

Dibangun dari data terbuka: laporan banjir warga ([PetaBencana.id](https://petabencana.id)),
cuaca historis ([Open-Meteo](https://open-meteo.com)), dan geometri sungai serta batas wilayah
([OpenStreetMap](https://www.openstreetmap.org), dilengkapi batas kecamatan resmi dari portal
Pemprov DKI Jakarta serta Pemkab dan Pemkot Bekasi). Tidak memerlukan kunci API.

---

## Isi singkat

| | |
|---|---|
| Wilayah | Jabodetabek, kotak −6,75 s/d −5,95 LU · 106,40 s/d 107,25 BT |
| Periode data latih | 2022-01-01 s/d 2024-12-31 |
| Jumlah sampel | 24.334 (12.167 laporan banjir + 12.167 sampel non-banjir) |
| Jumlah fitur | 27 |
| Algoritme | Multinomial Logistic Regression (softmax, solver `lbfgs`) |
| Kelas keluaran | 5 kelas kedalaman; keluaran utama website = potensi banjir `1 − P(Aman)` |
| Pengujian | 98 unit test, termasuk uji kesetaraan model Python ↔ JavaScript |

### Kelas kedalaman

| Kelas | Nama | Kedalaman | Sampel |
|---|---|---|---|
| 0 | Aman / tidak banjir | < 5 cm | 12.258 |
| 1 | Rendah (genangan) | 5 – 29 cm | 2.085 |
| 2 | Sedang | 30 – 69 cm | 4.981 |
| 3 | Tinggi | 70 – 149 cm | 3.893 |
| 4 | Sangat tinggi | ≥ 150 cm | 1.117 |

Ketimpangan itu penting: kelas "Rendah" dan "Sangat tinggi" masing-masing hanya mengisi
8,6% dan 4,6% data, dan keduanya pula yang nanti gagal diprediksi.

---

## Hasil dan batasannya

Bagian ini ditulis apa adanya, termasuk hal-hal yang **belum** berhasil.

### Yang berhasil

Sebagai pembeda **banjir vs aman** — yang ternyata satu-satunya hal yang benar-benar bisa
dilakukan model ini — hasilnya kuat (pembagian data acak per hari, 80:20):

| Metrik biner | Model | Baseline | |
|---|---|---|---|
| ROC-AUC | **0,807** | 0,500 (acak) | ✓ |
| PR-AUC | **0,788** | 0,504 (prevalensi) | ✓ |
| Brier (kecil lebih baik) | **0,179** | — | |
| ECE (kalibrasi) | **0,036** | — | |

Ambang keputusan bisa dipilih sesuai kebutuhan — recall tinggi untuk peringatan dini,
presisi tinggi untuk pelaporan:

| Ambang | Recall | Precision | Alarm palsu |
|---|---|---|---|
| 0,2 | 0,979 | 0,591 | 68,8% |
| 0,3 | 0,930 | 0,637 | 53,8% |
| 0,4 | 0,835 | 0,677 | 40,5% |
| **0,5** | **0,732** | **0,725** | **28,1%** |
| 0,6 | 0,612 | 0,782 | 17,3% |
| 0,7 | 0,424 | 0,832 | 8,7% |

Tidak ada ambang yang "benar" — menaikkannya menukar banjir yang tertangkap dengan alarm
palsu yang berkurang. Website memakai 0,5.

Kalibrasinya juga baik (ECE 0,036), jadi skornya layak dibaca sebagai peluang, bukan
sekadar urutan. Perbandingan skor rata-rata dengan kejadian sebenarnya per bin:

| Bin skor | n | Prediksi | Aktual |
|---|---|---|---|
| 0,0 – 0,1 | 384 | 0,058 | 0,034 |
| 0,1 – 0,2 | 444 | 0,151 | 0,090 |
| 0,2 – 0,3 | 497 | 0,248 | 0,247 |
| 0,3 – 0,4 | 572 | 0,346 | 0,420 |
| 0,4 – 0,5 | 568 | 0,452 | 0,461 |
| 0,5 – 0,6 | 571 | 0,548 | 0,529 |
| 0,6 – 0,7 | 691 | 0,652 | 0,689 |
| 0,7 – 0,8 | 783 | 0,748 | 0,806 |
| 0,8 – 0,9 | 492 | 0,846 | 0,874 |
| 0,9 – 1,0 | 12 | 0,909 | 0,833 |

Penyimpangan terbesar ada di bin 0,3–0,4 (model menebak 0,346, kenyataannya 0,420) dan
0,7–0,8 (0,748 vs 0,806): model sedikit **terlalu hati-hati** di tengah dan di atas. Bin
teratas hanya berisi 12 sampel, jadi angkanya tidak berarti banyak.

Pada skema yang sama, model juga mengalahkan baseline pada ketiga metrik 5 kelas:

| Metrik 5 kelas | Model | Baseline | |
|---|---|---|---|
| Log Loss (kecil lebih baik) | **1,157** | 1,334 | ✓ |
| QWK (1 = sempurna) | **0,259** | 0,000 | ✓ |
| MCC (1 = sempurna) | **0,246** | 0,000 | ✓ |

Angka-angka itu bukan kebetulan satu pembagian data. Validasi silang **5 lipatan**
(dikelompokkan per hari, supaya satu hari tidak pernah terbelah antara latih dan uji)
memberi Log Loss **1,215 ±0,045**, QWK **0,230 ±0,023**, dan MCC **0,203 ±0,029**.
Simpangannya kecil dan ketiganya tetap di atas baseline (Log Loss baseline 1,318).

Uji label diacak menghasilkan QWK dan MCC ±0,000 — **tidak ada kebocoran data.**

Seluruh angka di bagian ini dihasilkan satu perintah, tanpa jaringan dan tanpa menyentuh
model terlatih — `python backend/periksa_akurasi.py` — dan tersimpan apa adanya di
`cache_banjir/laporan_akurasi_mnlr.json`.

### Yang belum berhasil

Model ini **belum bisa menebak kedalaman**, dan tidak boleh dipakai untuk itu:

| Kelas | Recall acak (n uji 5.014) | Recall kronologis (n uji 8.838) |
|---|---|---|
| Aman | 0,907 | 0,901 |
| Rendah | 0,004 | 0,001 |
| Sedang | 0,374 | 0,241 |
| Tinggi | 0,103 | 0,127 |
| Sangat tinggi | **0,000** | **0,000** |

Kelas "Sangat tinggi" **tidak pernah sekali pun diprediksi.** Dari 671 kejadian "Tinggi"
yang sebenarnya, 418 diprediksi "Aman"; dari 223 kejadian "Sangat tinggi", 146 diprediksi
"Aman". Model praktis hanya memakai empat dari lima kelas, dan hanya dua di antaranya
dengan recall berarti. Kelas tepat 54,7%; selisih maksimal satu kelas 70,8%.

Pada **uji kronologis** (latih s/d 2024-05-07, uji dari 2024-05-29, jeda 21 hari) model
masih mengalahkan baseline pada Log Loss (**1,350** vs 1,394), tapi QWK turun dari 0,259
ke **0,142**. Artinya model lebih bisa diandalkan untuk *memperingkat risiko* di periode
baru daripada untuk *menebak kedalaman* di periode baru.

### Lima kelas itu, pada praktiknya, satu keputusan biner

Dugaan yang muncul dari dua bagian di atas — QWK rendah tapi ROC-AUC tinggi — diuji
langsung: satu model dilatih **khusus sebagai biner** (`kelas > 0`), lalu dibandingkan
dengan model 5 kelas yang dipakai biner lewat `1 − P(Aman)`. Kalau kelas kedalaman memang
menyumbang informasi, model 5 kelas seharusnya unggul.

| Skema | Model | ROC-AUC | Log Loss biner | Brier |
|---|---|---|---|---|
| A. acak per hari | 5 kelas | 0,807 | 0,533 | 0,179 |
| A. acak per hari | biner | 0,806 | 0,535 | 0,180 |
| C. kronologis (rata-rata potongan 0,6 / 0,7 / 0,8) | 5 kelas | 0,714 | 0,646 | 0,227 |
| C. kronologis (rata-rata potongan 0,6 / 0,7 / 0,8) | biner | 0,715 | 0,647 | 0,227 |

Selisihnya ≤ 0,003 — di dalam derau. **Model biner yang dibuat khusus tidak lebih baik
sedikit pun**, jadi empat kelas kedalaman tambahan tidak menambah maupun mengurangi
kemampuan model memutuskan ada-tidaknya banjir. Mempertahankan lima kelas tidak merugikan
(gratis, dan menyimpan petunjuk kedalaman yang lemah), tapi menggantinya dengan model biner
juga tidak akan menguntungkan. Karena itu modelnya **tidak diubah**; yang diubah tampilannya.

Website kini menonjolkan **potensi banjir** sebagai keluaran utama, mewarnai peta menurut
skor itu dalam lima pita (< 20%, 20–40%, 40–60%, 60–80%, ≥ 80%), dan menurunkan lima kelas
kedalaman menjadi keterangan tambahan yang tertutup secara bawaan. Pewarnaan lama memakai
kelas `argmax`, yang pada satu simulasi hujan membuat **86 dari 194 wilayah** (181 kecamatan
+ 13 kota/kabupaten) berlabel "Aman" padahal potensi banjirnya ≥ 50% — misalnya
`P(Aman) = 0,395`, yang tampil sebagai "Aman" berdampingan dengan "potensi 61%". Pita biner
menghilangkan kontradiksi itu.

Angka-angka teknis di atas sengaja **tidak** ditampilkan di website. Halaman itu hanya
memuat satu ukuran kinerja yang bisa dibaca tanpa latar statistik — “dari wilayah yang
ditandai berisiko, 73% memang tercatat banjir” (presisi pada ambang 0,5) — ditemani tiga
kartu “yang sudah bisa / belum bisa / perlu diingat”. README inilah catatan teknisnya.

Kalimat ringkas untuk laporan: *model ini pendeteksi banjir/tidak banjir dengan ROC-AUC 0,81
di dalam periode dan 0,71–0,73 di periode baru; kelas kedalamannya terbukti tidak menambah
informasi, karena model biner yang dilatih khusus memberi hasil identik.*

### Rentang data: lebih banyak tidak berarti lebih baik

Tiga rentang dilatih dan diuji dengan skema yang sama. Hipotesis awal — bahwa menambah
data akan memperbaiki model — **diuji dan ditolak:**

| Metrik | 2024 (15.306) | **2022–2024 (24.334)** | 2020–2024 (32.548) |
|---|---|---|---|
| Log Loss acak | 1,046 (base 1,208) | **1,157 (base 1,334)** | 1,151 (base 1,216) |
| → selisih vs baseline | −0,162 | **−0,177** | −0,065 |
| QWK acak | **0,311** | 0,259 | 0,155 |
| MCC acak | 0,236 | **0,246** | 0,165 |
| Log Loss k-fold | 1,179 ±0,065 | **1,215 ±0,045** | 1,253 ±0,088 |
| Log Loss kronologis | 1,216 (base 1,192) ✗ | **1,350 (base 1,394) ✓** | 1,455 (base 1,482) ✓ |
| QWK kronologis | 0,092 | **0,142** | 0,029 |
| ROC-AUC | 0,786 | **0,807** | 0,728 |
| PR-AUC | 0,716 | **0,788** | 0,644 |
| Brier / ECE | 0,189 / 0,069 | **0,179 / 0,036** | 0,212 / 0,070 |

Rentang 2020–2024 — data terbanyak — justru **paling buruk di hampir semua metrik.**
Rentang **2022–2024 dipilih** karena menang pada ROC-AUC, PR-AUC, kalibrasi, kestabilan
antar-lipatan, dan satu-satunya yang mengalahkan baseline pada uji kronologis dengan QWK
tertinggi di skema itu. Model 2024 menang pada Log Loss dan QWK acak, tapi *gagal* pada
uji kronologis — skema yang paling menyerupai pemakaian nyata.

`class_weight="balanced"` juga diuji pada keempat kombinasi. Ia memang membuat kelima
kelas terprediksi, tapi **kalah dari baseline pada Log Loss** di kedua skema (1,373 dan
1,494 vs baseline 1,334 dan 1,394), dan precision "Sangat tinggi" hanya 0,075 — sekitar
93% alarm palsu. Karena itu model dikirim dengan `CLASS_WEIGHT = None`.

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

# Seluruh 98 unit test, termasuk kesetaraan Python <-> JavaScript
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
python backend/model.py latih --mulai 2022-01-01 --akhir 2024-12-31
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

Tambahkan `--hanya-model` untuk memperbarui `model_mnlr.js` saja, tanpa menyentuh
`wilayah.js` — berguna karena ekspor wilayah memakai kuota Open-Meteo Elevation.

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
- **GIS DPMPTSP Pemprov DKI Jakarta** — batas 42 kecamatan DKI Jakarta. Berbeda dengan
  dua sumber Bekasi di bawah, kecamatan DKI *ada* di OpenStreetMap, tetapi sangat kasar:
  median 46 simpul per kecamatan (Johar Baru hanya 9 — praktis segi sembilan) melawan
  2.148 simpul di sumber resmi. Karena itu poligon resmi **menggantikan** poligon OSM
  (`ganti=True` pada `BATAS_LOKAL`), bukan menambalnya. Layanan ArcGIS publik, skema RBI
  (`wadmkc`, `wadmkk`, `kdcpum`). **Portal tidak mencantumkan lisensi** (`copyrightText`
  kosong) — tanyakan ke dinas terkait sebelum memakai ulang. Tersimpan di
  `cache_banjir/batas_kecamatan_dki.geojson` berikut jejak sumbernya.
- **Satu Peta Kabupaten Bekasi** (Diskominfosantik Kab. Bekasi) — batas 23 kecamatan
  Kabupaten Bekasi, yang **tidak ada di OpenStreetMap**. Properti memuat kode resmi
  BPS/Kemendagri. Diambil dari endpoint internal portal yang tidak terdokumentasi, dan
  **portal tidak mencantumkan lisensi** — tanyakan ke dinas terkait sebelum memakai ulang.
  Tersimpan di `cache_banjir/batas_kecamatan_bekasikab.geojson` berikut jejak sumbernya.
- **Portal Kelurahan Kota Bekasi** (Pemkot Bekasi) — batas 12 kecamatan Kota Bekasi,
  juga **tidak ada di OpenStreetMap**. Berkas statis publik, kode Kemendagri pada
  `kode_kec`. **Portal tidak mencantumkan lisensi.** Tersimpan di
  `cache_banjir/batas_kecamatan_bekasikota.geojson` berikut jejak sumbernya.

Ketiga berkas batas resmi itu disimpan apa adanya, tetapi **disederhanakan saat
diekspor** ke peta (`SIMPLIFIKASI_DEG`, Douglas-Peucker 0,00005 derajat atau ~5,6 m).
Tanpa itu 35 wilayah Bekasi memikul 77% dari seluruh simpul peta; berkas DKI sendiri
menyusut dari 104.564 menjadi 9.618 simpul (9,2%). Setelah disederhanakan, `wilayah.js`
berukuran 1.148 KB — turun dari 1.727 KB sebelum penyederhanaan, naik dari 981 KB
setelah DKI masuk — dan Bekasi maupun DKI masih jauh lebih rinci daripada poligon OSM.

### Mencampur sumber: yang diperiksa setelah DKI masuk

Mengganti poligon OSM dengan poligon resmi berisiko meninggalkan celah di perbatasan,
karena tetangganya (Depok, Tangerang, Bogor) masih memakai OSM. Pengukuran pada kisi
~55 m di seluruh kotak DKI:

| | Luas |
|---|---|
| Cakupan bertambah | +9,87 km² |
| Cakupan hilang | −3,57 km² |
| **Selisih bersih** | **+6,30 km²** |

Dari 3,57 km² yang hilang, 2,98 km² adalah celah tipis (≤120 m) di jahitan dengan
tetangga OSM, dan 0,60 km² berada di luar — hampir semuanya pesisir Jakarta Utara,
tempat poligon OSM yang kasar menjorok ke laut. Di koridor perbatasan DKI–Bekasi, dua
sumber resmi yang saling bebas justru **menutup** celah: dari 2,57 km² menjadi 2,03 km².
Jadi integrasi ini mengurangi celah secara keseluruhan; yang tersisa akan hilang kalau
Depok dan Tangerang kelak memakai batas resmi juga.

> **Peringatan.** Proyek ini dibuat untuk belajar dan bereksperimen. Jangan dipakai sebagai
> dasar keputusan keselamatan atau peringatan dini. Untuk informasi banjir resmi, rujuk
> BNPB, BPBD setempat, dan BMKG.
