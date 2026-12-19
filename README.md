# Arah Meja

Arah Meja mencari benda di foto meja berdasarkan deskripsi bahasa Indonesia. Ketik **gelas biru**, lalu pilih **Cari benda**. Pada foto contoh, aplikasi menandai gelas dengan kotak kuning dan membacakan "Benda terdeteksi arah jam 11. Perkiraan jarak sedang."

Proyek Visi Komputer Universitas Telkom ini membandingkan OWLv2 Base Patch-16 Ensemble dan Grounding DINO Tiny. Keduanya memakai bobot pralatih tanpa pelatihan ulang. OWLv2 menjadi pilihan awal karena pada pengujian proyek ini lebih banyak target ditemukan dengan benar dan lebih sedikit alarm palsu.

![OWLv2 menandai gelas biru di kiri atas foto dan menampilkan arah jam 11](assets/arah-meja.png)

[Instalasi](#instalasi-di-windows) · [Cara pakai](#cara-pakai) · [Hasil](#hasil-uji) · [Pemecahan masalah](#pemecahan-masalah) · [Artikel](paper/Artikel_Pencarian_Benda.pdf)

## Instalasi di Windows

Jalankan perintah berikut di PowerShell. Gunakan **Python 3.14.3 64-bit**. Aplikasi memeriksa versi Python sampai nomor patch, PyTorch 2.13.0+cpu, versi pustaka, kode inferensi, dan berkas model terhadap [konfigurasi uji akhir](results/konfigurasi_final.json). Versi Python 3.14 lain dapat gagal pada saat pencarian pertama.

### 1. Ambil kode dan pasang dependensi

Jika folder proyek sudah ada, buka terminal di folder yang berisi `app.py` dan lewati dua perintah pertama.

```powershell
git clone https://github.com/NabilHilmi21/assistive-vg.git
cd assistive-vg
py -3.14 --version
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
.\.venv\Scripts\python.exe -m pip check
```

[requirements-ui.txt](requirements-ui.txt) sudah menyertakan [requirements.txt](requirements.txt) dan versi Starlette yang digunakan untuk menampilkan foto dan memutar audio. Gunakan Python dari `.venv` untuk semua langkah berikutnya.

### 2. Siapkan model

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_models
```

Perintah ini mengambil revisi model yang tercatat dalam konfigurasi dan memeriksa sidik SHA-256 setiap berkas. Unduhan awal kedua model memerlukan sekitar 1,31 GB di luar paket Python. Jika hanya ingin mencoba OWLv2, tambahkan `owlv2` di akhir perintah. Untuk menyiapkan Grounding DINO saja, gunakan `gdino`.

Bobot tersimpan di `$HOME\.cache\huggingface\hub` secara bawaan. Jika memakai lokasi lain, tetapkan `$env:HF_HUB_CACHE` ke folder yang sama saat menyiapkan model dan menjalankan aplikasi. Setelah model siap, deteksi dapat berjalan tanpa internet.

### 3. Jalankan aplikasi

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka [http://127.0.0.1:8501](http://127.0.0.1:8501) atau alamat yang tercetak di terminal. Biarkan terminal terbuka. Tekan `Ctrl+C` untuk menghentikan server. Untuk penggunaan berikutnya cukup jalankan langkah 3.

## Cara pakai

1. Pilih **Contoh**, **Unggah**, atau **Kamera**. Foto contoh berasal dari data validasi. Untuk kamera, izinkan akses di peramban lalu ambil satu foto.
2. Ketik nama benda, atribut, atau posisi relatif. Contohnya `dompet`, `gelas biru`, dan `pulpen di kiri buku`. Gunakan frasa singkat karena terjemahan memakai [kamus frasa](src/translator.py).
3. Pilih model dan tekan **Cari benda**. Pencarian pertama juga memuat bobot. Untuk membandingkan model, pertahankan foto dan kueri, ganti model, lalu tekan tombol yang sama.
4. Baca arah atau dengarkan panduan. Jika pemutaran otomatis diblokir, tekan tombol putar pada pemutar audio.

Unggahan menerima JPG, PNG, dan WebP hingga 15 MB, maksimal 24 megapiksel dan 6.000 piksel per sisi. Aplikasi memperingatkan jika rata-rata intensitas abu-abu kurang dari 40 pada skala 0 sampai 255. Pengguna tetap bisa melanjutkan pencarian.

**Privasi dan suara.** Foto serta teks pencarian diproses di komputer lokal. Saat **Bacakan hasil** aktif, gTTS mengirim kalimat panduan umum ke Google untuk menghasilkan MP3. Matikan opsi ini untuk penggunaan luring. Jika suara gagal, hasil teks tetap tersedia.

## Cara membaca hasil

Pusat foto menjadi pusat jam. Jam 12 berarti atas, jam 3 kanan, jam 6 bawah, dan jam 9 kiri. Jika pusat kotak berada di zona tengah, aplikasi menjawab "tepat di tengah". Jarak dekat, sedang, atau jauh diperkirakan dari proporsi luas kotak terhadap foto. Benda besar bisa tampak dekat walau letaknya jauh.

Sistem menerjemahkan kueri ke bahasa Inggris, menyesuaikan kontras dengan CLAHE, lalu mencari kandidat yang skornya melewati ambang. Ambang OWLv2 sebesar 0,347 dan Grounding DINO 0,543 dengan ambang teks 0,25. Skor ini menentukan kandidat yang diterima. Nilainya tidak menyatakan persentase akurasi.

Untuk beberapa warna, sistem memeriksa piksel pada foto asli. Untuk kueri posisi, sistem mencari benda sasaran dan benda acuan. Jika acuan tidak terdeteksi, sistem masih dapat memilih sasaran dengan skor tertinggi. Posisi relatifnya belum terkonfirmasi. Jika tidak ada kandidat yang memenuhi syarat, sistem menjawab "Benda tidak ditemukan".

## Hasil uji

Data berasal dari 14 video pada satu meja kerja. Lima foto dari setiap video masuk ke bagian yang sama. Empat video digunakan untuk validasi dan penentuan ambang. Sepuluh video lainnya menghasilkan 50 foto uji dengan 200 kueri yang memiliki target dan 50 kueri tanpa target.

| Ukuran pada data uji | OWLv2 | Grounding DINO |
| --- | ---: | ---: |
| Lokalisasi tepat, IoU ≥ 0,5 | 112/200 (56%) | 97/200 (48,5%) |
| Alarm palsu saat target tidak ada | 1/50 (2%) | 5/50 (10%) |
| Rerata IoU | 0,513 | 0,454 |
| Arah jam tepat | 115/200 (57,5%) | 100/200 (50%) |
| Arah dengan toleransi satu jam | 125/200 (62,5%) | 111/200 (55,5%) |

IoU mengukur luas irisan kotak prediksi dan kotak anotasi dibagi luas gabungannya. Pada kueri positif yang tidak dijawab, IoU bernilai nol. Dua benda bisa berada di sektor jam yang sama. Akibatnya, jawaban arah dapat benar meskipun sistem salah memilih benda.

Dalam [pengukuran waktu terpisah](results/validasi_18/latensi.csv) pada 20 kueri validasi setelah tiga pemanasan, median waktu per kueri mencapai 7,55 detik untuk OWLv2 dan 14,88 detik untuk Grounding DINO. Pengukuran memakai Ryzen 7 7435HS, RAM 16 GB, enam utas CPU dan satu foto per proses. Waktu ini mencakup pemrosesan foto RGB di memori hingga jawaban, tanpa pemuatan model, antarmuka, atau suara. [Catatan metode](results/validasi_18/metode.json) menjelaskan urutan pengukuran.

**Batas penggunaan.** Arah acuan dihitung dari anotasi foto. Pengujian belum mengukur posisi fisik atau keberhasilan pengguna tunanetra menjangkau benda. Hasil pada satu meja belum tentu berlaku di tempat lain.

## Struktur repositori

| Lokasi | Isi |
| --- | --- |
| [app.py](app.py), [app.css](app.css), [.streamlit/config.toml](.streamlit/config.toml) | Antarmuka, tampilan, dan pengaturan server lokal |
| [src/](src/) | Detektor, kamus, pemilihan kandidat, geometri, metrik, dan suara |
| [eval.py](eval.py), [calibrate.py](calibrate.py), [freeze.py](freeze.py) | Fungsi inferensi, pemilihan ambang, dan pemeriksaan konfigurasi yang juga dipakai aplikasi |
| [scripts/](scripts/) | Persiapan model, ekstraksi foto, dan pemeriksaan data |
| [dataset/](dataset/) | Foto validasi dan uji, anotasi COCO, metadata, serta kueri. Folder `raw_images` berisi foto percobaan awal |
| [results/](results/) | Konfigurasi terkunci, eksperimen validasi, dan hasil uji akhir |
| [paper/](paper/) | Artikel dan lampiran evaluasi dalam format Word dan PDF |

## Memeriksa data dan hasil

Buka [ringkasan](results/test_final/ringkasan.csv), [hasil per kueri](results/test_final/per_kueri.csv), atau [metrik per kelompok](results/test_final/metrik.csv). [Lampiran evaluasi](paper/Lampiran_Evaluasi.pdf) memuat interval kepercayaan dan rincian per video.

Untuk memeriksa dataset, konfigurasi kedua model, dan menghitung ulang tabel dari prediksi tersimpan, jalankan perintah berikut setelah menyiapkan **kedua** model.

```powershell
.\.venv\Scripts\python.exe scripts/qc_dataset.py
.\.venv\Scripts\python.exe freeze.py
.\.venv\Scripts\python.exe report_test.py --output local/cek-hasil
```

Gunakan folder keluaran baru setiap kali menjalankan [report_test.py](report_test.py). Skrip membaca [prediksi asli](results/test_final/hasil.json) tanpa mengulang inferensi. Gunakan data validasi untuk mencoba parameter baru agar data uji tetap terpisah.

## Pemecahan masalah

| Gejala | Langkah pemeriksaan |
| --- | --- |
| Model belum siap atau berkasnya berbeda | Jalankan kembali `scripts.prepare_models` dari folder proyek. Jika cache berisi revisi yang berubah, pilih folder cache baru melalui `HF_HUB_CACHE` dan unduh kembali. |
| Lingkungan CPU berbeda | Periksa `.\.venv\Scripts\python.exe --version` dan `.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__)"`. Cocokkan dengan versi pada bagian instalasi. |
| Foto atau audio gagal dimuat | Pastikan server dijalankan dari `.venv` dengan dependensi `requirements-ui.txt`. Untuk suara, periksa juga koneksi internet. |
| Kamera tidak tersedia | Periksa izin kamera peramban atau gunakan **Unggah**. |
| Perubahan kode belum terlihat | Hentikan dan jalankan ulang server. Pemantauan perubahan berkas dinonaktifkan di konfigurasi lokal. |
