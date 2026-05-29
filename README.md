# 📈 InvestSmart SPK
**Sistem Pendukung Keputusan Pemilihan Instrumen Investasi untuk Generasi Z**  
Metode: **ROC (Rank Order Centroid)** + **TOPSIS**

---

## 🚀 Cara Menjalankan

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Jalankan aplikasi
streamlit run app.py
```

---

## 🗂️ Struktur File

```
spk_investasi/
├── app.py                  # Aplikasi utama Streamlit
├── dataset_investasi.csv   # Dataset 30+ instrumen investasi
├── requirements.txt        # Dependensi Python
└── README.md               # Dokumentasi ini
```

---

## 📐 Arsitektur & Logika

### Alur Sistem
```
Input Budget → Filter Instrumen → Input Ranking Kriteria
    → Hitung Bobot ROC → Jalankan TOPSIS → Tampilkan Top 3
```

### Metode ROC
Mengonversi urutan ranking pengguna menjadi bobot numerik:

$$w_j = \frac{1}{n} \sum_{k=j}^{n} \frac{1}{k}$$

### Metode TOPSIS
1. Normalisasi matriks keputusan (Vector Normalization)
2. Pembobotan dengan bobot ROC
3. Menentukan Solusi Ideal Positif (A⁺) dan Negatif (A⁻)
4. Menghitung jarak D⁺ dan D⁻
5. Menghitung nilai preferensi: **C* = D⁻ / (D⁺ + D⁻)**

---

## 🎯 6 Kriteria Evaluasi

| Kode | Nama                     | Tipe    | Satuan    |
|------|--------------------------|---------|-----------|
| K1   | Tingkat Risiko           | Cost    | Skala 1-5 |
| K2   | Minimal Modal Pembelian  | Cost    | Rupiah    |
| K3   | Return 1 Tahun Terakhir  | Benefit | %         |
| K4   | Likuiditas / Pencairan   | Benefit | Skala 1-5 |
| K5   | Biaya Transaksi / Pajak  | Cost    | %         |
| K6   | Fleksibilitas Pembayaran | Benefit | Skala 1-5 |

---

## 📄 Format CSV Dataset

Pastikan file `dataset_investasi.csv` memiliki kolom:

```
Nama Produk, Jenis Aset, K1, K2, K3, K4, K5, K6
```

Upload melalui **Halaman Data Master → Upload Dataset CSV**.

---

## 🔮 Pengembangan Selanjutnya (Saran)

- [ ] Integrasi API harga emas & saham real-time
- [ ] Analisis sensitivitas bobot (Sensitivity Analysis)
- [ ] Perbandingan side-by-side dua instrumen
- [ ] Export laporan PDF lengkap
- [ ] Autentikasi user & penyimpanan histori analisis
- [ ] Mode "Simulasi Return" berdasarkan nominal investasi

---

> ⚠️ **Disclaimer**: Aplikasi ini bersifat edukatif untuk keperluan akademik. Bukan merupakan saran investasi resmi.
