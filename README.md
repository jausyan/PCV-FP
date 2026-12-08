# Proyek 2 – Pengukuran Subjek dan Objek dengan Stereo Camera

by El Jausyan — Pengolahan Citra dan Video (individu)

Program mengukur **tinggi orang** dan **panjang / lebar / tinggi objek yang dipegang** (dalam cm)
dari **video** stereo camera. Hanya memakai **OpenCV + NumPy** (`pyrealsense2` hanya untuk membaca kamera).

- Video rekaman: _TODO (taruh link / file video di sini)_

## 1. Kamera

Intel RealSense **T265**: dua kamera fisheye (kiri/kanan) berjarak ±64 mm, resolusi 848×800, diambil
dari satu pipeline sehingga kiri dan kanan sinkron. Karena lensanya fisheye, kalibrasi dan rectification
memakai model `cv2.fisheye`.

## 2. Struktur program

| File | Fungsi |
|---|---|
| `src/config.py` | Pengaturan: kamera, ukuran chessboard (10×7 sudut dalam), path |
| `src/cameras.py` | Pembaca kamera stereo (T265 atau dua kamera UVC) |
| `src/capture.py` | Ambil pasangan gambar chessboard (otomatis, hanya pose baru, corner digambar di layar) |
| `src/calibrate.py` | Kalibrasi tiap kamera + kalibrasi stereo + rectification → `stereo_params.npz` |
| `src/record.py` | Rekam video stereo (`videos/left.avi`, `videos/right.avi`) |
| `src/rectify_demo.py` | Bukti rectification (garis horizontal sebelum/sesudah) |
| `src/measure.py` | Disparity → jarak → ukuran (cm) dari video |
| `src/evaluate.py` | Bandingkan hasil dengan ukuran manual |
| `src/factory_params.py` | Sementara: parameter bawaan pabrik T265 (pembanding / cadangan) |

Menjalankan (dari folder project):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/capture.py      # 1. ambil gambar chessboard
.venv/bin/python src/calibrate.py    # 2. kalibrasi -> stereo_params.npz
.venv/bin/python src/record.py       # 3. rekam video (r = mulai/stop)
.venv/bin/python src/rectify_demo.py # 4. bukti rectification
.venv/bin/python src/measure.py      # 5. ukur (pilih kotak PERSON lalu OBJECT)
.venv/bin/python src/evaluate.py --person-height 170 --obj-width 8 --obj-height 20 --obj-length 8
```

## 3. Kalibrasi

Chessboard 10×7 sudut dalam, diambil dari berbagai posisi dan sudut. Setiap kamera dikalibrasi
dengan `cv2.fisheye.calibrate` (matriks intrinsik K dan distorsi D), lalu pose relatif kanan terhadap
kiri (R, T, baseline) dihitung dari sudut chessboard yang sudah di-undistort.

Contoh gambar kalibrasi (kiri | kanan), dengan sudut chessboard yang terdeteksi:

![corners 001](sample/calibration/corners/pair_001.jpg)
![corners 005](sample/calibration/corners/pair_005.jpg)
![corners 009](sample/calibration/corners/pair_009.jpg)
![corners 014](sample/calibration/corners/pair_014.jpg)

Gambar mentah ada di `sample/calibration/left` dan `sample/calibration/right`.

| Hasil kalibrasi | Nilai |
|---|---|
| Jumlah pasangan gambar valid | _TODO_ |
| RMS kiri / kanan / stereo (piksel) | _TODO_ |
| Baseline (mm) | _TODO_ (spesifikasi T265 ≈ 64 mm) |
| Ukuran kotak chessboard (mm) | _TODO (ukur dengan penggaris)_ |

> Catatan: isi tabel dari output `calibrate.py`. Jika memakai parameter pabrik (`factory_params.py`)
> sebagai pembanding atau cadangan, tuliskan dengan jelas di sini.

## 4. Rectification

Gambar kiri dan kanan diluruskan (`cv2.fisheye.initUndistortRectifyMap` + `remap`) menjadi dua gambar
pinhole 640×480 (f = 300 px). Setelah rectification, titik yang sama berada pada **baris yang sama**
(garis hijau horizontal) di kedua gambar:

![rectification](sample/rectification/rectify_demo.jpg)

## 5. Disparity dan jarak

1. `StereoSGBM` menghitung disparity `d` dari gambar kiri-kanan yang sudah di-rectify.
2. Jarak dihitung dengan **`Z = f · B / d`**, dengan `f` = focal length hasil rectification (piksel)
   dan `B` = baseline (mm).

## 6. Pengukuran

Pada kotak (ROI) orang dan objek, piksel yang kedalamannya dekat dengan median ROI dipertahankan
(segmentasi berbasis depth), lalu diambil bounding box (persentil 1–99 untuk membuang outlier).
Piksel diubah ke ukuran nyata:

```
ukuran (cm) = ukuran_piksel × Z / f / 10
```

- **Subjek:** tinggi orang.
- **Objek:** lebar, tinggi, dan panjang (rentang kedalaman Z yang terlihat kamera).
- Nilai akhir = median dari seluruh frame video.

## 7. Evaluasi

> TODO: isi setelah merekam dan mengukur (`evaluate.py`).

| Besaran | Manual (cm) | Program (cm) | Error (cm) | Error (%) |
|---|---|---|---|---|
| Tinggi orang | | | | |
| Lebar objek | | | | |
| Tinggi objek | | | | |
| Panjang objek | | | | |

## 8. Analisis dan keterbatasan

> TODO: tulis analisis, misalnya:
> - Error disparity membesar dengan jarak (`Z = f·B/d`, baseline hanya ≈ 64 mm).
> - Kamera harus tegak (tidak miring ke atas) agar seluruh tubuh terlihat dan tinggi bisa diukur.
> - Latar belakang berkontras rendah / membelakangi jendela menyebabkan disparity bolong.
> - Kualitas kalibrasi (jumlah dan variasi pose chessboard, ukuran kotak chessboard).
