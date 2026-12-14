# Siaga Banjir Jabodetabek — frontend

Website statis (HTML + CSS + JavaScript) yang menjalankan model **Multinomial Logistic
Regression** hasil `backend/model.py` langsung di dalam peramban. Tidak ada server
aplikasi: begitu berkas data diekspor, folder ini bisa di-hosting di mana saja.

```
frontend/
├── index.html            struktur halaman
├── css/style.css         tampilan (responsif)
├── js/mnlr.js            perhitungan fitur cuaca + prediksi MNLR (softmax)
├── js/app.js             pencarian wilayah, peta berwarna, panel hasil, tabel peringkat
├── data/model_mnlr.js    parameter model  ← dibuat oleh backend/model.py ekspor
├── data/wilayah.js       batas & fitur geografis kecamatan ← dibuat oleh backend/model.py ekspor
└── vendor/leaflet/       pustaka peta Leaflet 1.9.4 (lisensi BSD-2)
```

Batas kecamatan di `data/wilayah.js` berasal dari dua jenis sumber. Sebagian besar dari
OpenStreetMap; untuk DKI Jakarta (42 kecamatan) dan Bekasi (35 kecamatan) dipakai batas
resmi dari portal pemda, yang jauh lebih rinci. Khusus DKI, poligon resmi **menggantikan**
poligon OSM yang ada, bukan menambalnya. Rincian sumber dan catatan lisensinya ada di
README di akar proyek.

## Hubungan dengan backend

```
backend/model.py latih    →  model_banjir_mnlr.joblib
                             cache_banjir/dataset_fitur_mnlr.csv

backend/model.py ekspor   →  frontend/data/model_mnlr.js   (window.MODEL_MNLR)
                             frontend/data/wilayah.js      (window.WILAYAH)

peramban                  →  Open-Meteo (cuaca langsung)
                          →  js/mnlr.js menghitung prediksi
                          →  peta & tabel peringkat
```

Backend tidak pernah dipanggil saat halaman dibuka. Yang dikirim ke frontend hanyalah
parameter model dan batas wilayah dalam bentuk berkas `.js`; cuaca terkini diambil
sendiri oleh peramban dari Open-Meteo.

Saat mengekspor, `backend/model.py` memverifikasi bahwa `js/mnlr.js` menghasilkan
probabilitas yang sama dengan scikit-learn. Selisih yang diterima adalah 0 mutlak, bukan
sekadar mendekati nol.

## Membuat / memperbarui data

Dari akar proyek (satu tingkat di atas folder ini):

```bash
python backend/model.py latih                # melatih model (memakai cache_banjir/)
python backend/model.py ekspor               # model + wilayah -> frontend/data/
python backend/model.py ekspor --hanya-model # cukup model, bila wilayah sudah ada
cd backend && python -m unittest periksa     # 98 test, termasuk kesetaraan mnlr.js
```

Urutannya penting: `latih` dulu, lalu `ekspor`. Kalau dibalik, halaman akan memakai model
lama tanpa memberi tanda apa pun.

## Menjalankan

```bash
cd frontend
python -m http.server 8000
```

Lalu buka <http://localhost:8000>. Berkas `index.html` juga bisa dibuka langsung dengan
klik dua kali, tetapi peta dasar OpenStreetMap bisa tidak tampil tanpa server lokal.
Untuk dipublikasikan, unggah seluruh isi folder `frontend/` ke hosting statis apa pun
(GitHub Pages, Netlify, dan sejenisnya).

Bila muncul pesan **“Data belum lengkap”**, berkas di `data/` belum dibuat — jalankan
`python backend/model.py ekspor`. Pesan itu menyebutkan berkas mana yang hilang.

## Cara kerja prediksi

1. Setiap kecamatan diwakili hingga 7 titik sampel (`MAKS_TITIK_PER_KECAMATAN`). Fitur
   geografisnya (elevasi, elevasi relatif 500 m, jarak ke sungai/kanal) dihitung saat
   ekspor dengan fungsi yang sama seperti saat pelatihan.
2. Peramban mengambil cuaca per jam (4 hari terakhir + 2 hari prakiraan) dari Open-Meteo
   untuk setiap sel grid 0,1° dalam satu permintaan, lalu menghitung fitur hujan 1–72 jam,
   kelembapan, tekanan, dan kelembapan tanah.
3. `mnlr.js` menjalankan pipeline yang sama dengan scikit-learn (clip → imputasi median →
   log1p → StandardScaler → softmax). Risiko kecamatan = rata-rata peluang titik-titiknya.
4. Mode **Simulasi hujan** memakai hujan yang diketik pengguna untuk semua wilayah;
   kelembapan dan tekanan diisi nilai tengah data latih.

## Batasan

- Sampel “tidak banjir” pada data latih dibuat otomatis, sehingga *potensi banjir*
  adalah skor relatif, bukan peluang kejadian sebenarnya.
- Laporan PetaBencana terkonsentrasi di Jakarta; prediksi untuk Kabupaten Bogor,
  Tangerang, dan Bekasi lebih kurang pasti.
- Peta memuat 180 dari 183 kecamatan Jabodetabek. Yang belum terpisah hanya Cilodong,
  Cimanggis, dan Sukmajaya (Kota Depok): ketiganya digabung menjadi satu blok
  `Kota Depok (wilayah lain)`. Namanya tetap bisa dicari dan tetap mendapat prediksi,
  hanya batasnya yang tidak sendiri-sendiri.
- Bukan sistem peringatan resmi — ikuti informasi BMKG dan BPBD.
