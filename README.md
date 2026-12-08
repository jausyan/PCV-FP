# Proyek 2 – Pengukuran Subjek dan Objek dengan Stereo Camera

by El Jausyan

Pengolahan Citra dan Video. Program mengukur **tinggi orang** dan **panjang/lebar/tinggi objek yang dipegang** (cm)
dari video stereo camera yang dikalibrasi sendiri. Hanya OpenCV + NumPy.

## Struktur

| File | Fungsi |
|---|---|
| `src/config.py` | Kamera, resolusi, ukuran chessboard, path |
| `src/capture.py` | Ambil pasangan gambar chessboard (auto saat diam / `SPACE`) |
| `src/calibrate.py` | Kalibrasi tiap kamera + stereo + rectification -> `stereo_params.npz` |
| `src/record.py` | Rekam video stereo (`videos/left.avi`, `videos/right.avi`) |
| `src/rectify_demo.py` | Bukti rectification (garis horizontal sebelum/sesudah) |
| `src/measure.py` | Disparity -> jarak -> ukuran (cm) dari video |
| `src/evaluate.py` | Bandingkan dengan ukuran manual |

## Cara menjalankan

```bash
pip install -r requirements.txt
python src/capture.py        # 1. chessboard 9x6 (kotak 25 mm), berbagai posisi/sudut (>= 10 pasang valid)
python src/calibrate.py      # 2. hasil: stereo_params.npz
python src/record.py         # 3. rekam diri + objek (tekan r mulai/stop)
python src/rectify_demo.py   # 4. rectify_demo.png
python src/measure.py        # 5. pilih kotak PERSON lalu OBJECT di frame pertama (ENTER)
python src/evaluate.py --person-height 170 --obj-width 8 --obj-height 20 --obj-length 8
```

Resolusi saat merekam harus sama dengan saat kalibrasi.

## Metode

1. **Kalibrasi**: `findChessboardCorners` + `cornerSubPix`, `calibrateCamera` per kamera (K, distorsi),
   `stereoCalibrate` (R, T, baseline B).
2. **Rectification**: `stereoRectify` + `initUndistortRectifyMap` + `remap`; titik yang sama berada di baris yang sama.
3. **Disparity & jarak**: `StereoSGBM` menghasilkan disparity `d`; jarak `Z = f · B / d`
   (`f` dari `P1`, `B = |T|`).
4. **Pengukuran**: pada ROI, piksel dengan kedalaman dekat median dipertahankan (segmentasi berbasis depth),
   diambil bounding box (persentil 1–99 untuk menolak outlier). Ukuran nyata
   `ukuran_cm = ukuran_px · Z / f / 10`. Panjang (kedalaman) objek = rentang Z persentil 5–95.
   Nilai akhir = median dari seluruh frame.
5. **Evaluasi**: `evaluate.py` membandingkan median hasil program dengan ukuran manual.

## Hasil

> TODO: isi setelah merekam & mengukur.

- Video rekaman: _TODO (link / file)_
- Hasil kalibrasi: RMS kiri / kanan / stereo = _TODO_, baseline = _TODO_ mm
- Bukti rectification: `rectify_demo.png`

| Besaran | Manual (cm) | Program (cm) | Error (cm) | Error (%) |
|---|---|---|---|---|
| Tinggi orang | | | | |
| Lebar objek | | | | |
| Tinggi objek | | | | |
| Panjang objek | | | | |

## Analisis / keterbatasan

> TODO. Hal yang perlu dibahas: error vs. jarak (error disparity membesar ~Z²), kaki/kepala terpotong frame,
> kamera tidak tegak lurus, texture rendah pada baju polos (disparity bolong), kualitas kalibrasi.
