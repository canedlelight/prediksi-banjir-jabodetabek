# Siaga Banjir Jabodetabek — website prediksi (MNLR)

Website statis (HTML + CSS + JavaScript) yang menjalankan model **Multinomial Logistic
Regression** hasil `prediksi_banjir_jabodetabek_mnlr.py` langsung di browser.

```
website/
├── index.html            struktur halaman
├── css/style.css         tampilan (responsif)
├── js/mnlr.js            perhitungan fitur cuaca + prediksi MNLR (softmax)
├── js/app.js             pencarian wilayah, peta berwarna, panel hasil, tabel peringkat
├── data/model_mnlr.js    parameter model  ← dibuat oleh ekspor_web_mnlr.py
├── data/wilayah.js       batas & fitur geografis kecamatan ← dibuat oleh ekspor_web_mnlr.py
└── vendor/leaflet/       library peta Leaflet 1.9.4 (lisensi BSD-2)
```

## Membuat / memperbarui data

Dari folder proyek (satu tingkat di atas folder ini):

```bash
python prediksi_banjir_jabodetabek_mnlr.py latih   # melatih model (memakai cache_banjir/)
python ekspor_web_mnlr.py                          # model + wilayah -> website/data/
python ekspor_web_mnlr.py --hanya-model            # cukup model, bila wilayah sudah ada
python -m unittest -v test_ekspor_web_mnlr          # memastikan mnlr.js == scikit-learn
```

## Menjalankan

```bash
cd website
python -m http.server 8000
```

Lalu buka <http://localhost:8000>. File `index.html` juga bisa dibuka langsung (klik dua
kali), tetapi peta dasar OpenStreetMap bisa saja tidak tampil tanpa server lokal.
Untuk dipublikasikan, unggah seluruh isi folder `website/` ke hosting statis apa pun
(GitHub Pages, Netlify, dsb.).

## Cara kerja prediksi

1. Setiap kecamatan diwakili hingga 7 titik sampel (wilayah tanpa batas kecamatan di
   OSM: hingga 15 titik). Fitur geografisnya (elevasi, elevasi relatif 500 m, jarak ke
   sungai/kanal) dihitung saat ekspor dengan fungsi yang sama seperti saat pelatihan.
2. Browser mengambil cuaca per jam (4 hari terakhir + 2 hari prakiraan) dari Open-Meteo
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
- Batas kecamatan Kota Bekasi, Kabupaten Bekasi, serta Cilodong, Cimanggis, dan
  Sukmajaya (Depok) belum ada di OpenStreetMap; wilayah tersebut dihitung sebagai satu
  area dan nama kecamatannya tetap bisa dicari.
- Bukan sistem peringatan resmi — ikuti informasi BMKG dan BPBD.
