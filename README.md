# Unmix Suara

App Mac untuk memisahkan rekaman jadi layer **Suara**, **Noise**, dan **Gema**, dengan spektrogram berwarna per layer. Semua diproses di Mac sendiri.

- Seret audio atau video, tekan **Unmix**. Versi sementara bisa diputar lebih dulu, lalu disempurnakan.
- Tandai bagian yang salah tempat dengan Kotak atau Kuas, lalu pindahkan ke layer yang benar.
- Ekspor WAV 48 kHz 32-bit float per layer. Kalau semua layer dijumlahkan, hasilnya sama dengan rekaman asli.

## Pasang

Butuh Mac chip M dengan macOS 14 atau lebih baru.

1. Unduh DMG dari halaman [Releases](https://github.com/ahmdev02/unmix-suara/releases), buka, lalu seret **Unmix Suara** ke Applications.
2. App ini belum disahkan Apple, jadi macOS menahannya saat pertama dibuka. Buka **System Settings > Privacy & Security**, gulir ke bawah, lalu klik **Open Anyway**. Cukup sekali.
3. Saat pertama dipakai, app menawarkan mengunduh model AI (1,1 GB, atau ±2 GB dengan mode gema). Setelah itu app bisa dipakai tanpa internet.

WAV, MP3, M4A, AAC, FLAC, AIFF, MP4, dan MOV bisa langsung dibuka. MKV, MXF, dan OGG butuh ffmpeg. Tanpa ffmpeg, MP3 bisa bergeser sekitar 13 milidetik dari aslinya.

## Pasang dari kode sumber

Butuh Mac chip M, Python 3.13 dari python.org, ffmpeg, dan ruang kosong sekitar 5 GB. Model (±2 GB) diunduh saat pemasangan dan tidak disimpan di repo ini.

```bash
git clone https://github.com/ahmdev02/unmix-suara.git
cd unmix-suara
zsh pasang.sh
```

App terpasang di `~/Applications/Unmix Suara.app`. Jangan pindahkan folder repo setelah memasang; kalau dipindah, jalankan `zsh pasang.sh` lagi.

Untuk membuat DMG sendiri: `zsh pasang.sh`, lalu `zsh mac/buat_dmg.sh 1.0`. Hasilnya ada di folder `build`.

## Lewat terminal

```bash
.venv/bin/python unmix_cli.py rekaman.wav --ke folder-hasil
```

Tambahkan `--cepat` untuk satu model saja, `--gema` untuk memisahkan gema.

## Cara kerja

Mel-Band RoFormer (denoise) → MossFormer2 → gabungan: di atas 10 kHz memakai MossFormer2, dan saat jeda mengikuti model yang lebih senyap.

| 8 klip suara + noise buatan | SI-SDR |
|---|---|
| Belum diproses | 5,0 dB |
| Cepat (MossFormer2) | 12,1 dB |
| Terbaik (gabungan) | 13,4 dB |

Ujinya kecil dan noise-nya dicampur sendiri, jadi anggap sebagai gambaran. Di M1 Pro, 80 detik audio selesai dalam ±28 detik.

## Keterbatasan

- Gema pada rekaman mono masih lemah. Model gema utamanya hanya bekerja pada beda kiri-kanan.
- `engine/core.py` mengganti fungsi rotary milik `audio-separator`. Dengan `rotary-embedding-torch` 0.9.2, versi aslinya membuat model RoFormer mengeluarkan hasil kosong.

## Sumber model

- [MossFormer2_SE_48K](https://huggingface.co/alibabasglab/MossFormer2_SE_48K), Apache-2.0. Kode jaringannya ada di `engine/mossnet`.
- Mel-Band RoFormer denoise (aufr33) dan dereverb (anvuew), lewat [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator).
- UVR-DeEcho-DeReverb (FoxJoy), diunduh otomatis saat gema mono pertama kali dipakai.

## Lisensi

Kode app ini berlisensi [MIT](LICENSE). Pengecualiannya `engine/mossnet`, yang berasal dari ClearerVoice-Studio dan tetap [Apache-2.0](engine/mossnet/LICENSE). Model AI yang diunduh saat pemasangan mengikuti lisensi pembuatnya masing-masing.
