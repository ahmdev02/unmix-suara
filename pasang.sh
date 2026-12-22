#!/bin/zsh
# Pasang Unmix Suara: lingkungan Python, model AI (±2 GB), lalu app di ~/Applications.
set -e
cd "${0:A:h}"; D="$PWD"
PY=${PYTHON:-python3.13}
command -v $PY >/dev/null || { echo "Butuh Python 3.13 dari python.org"; exit 1; }
command -v ffmpeg >/dev/null || [ -x ~/.local/bin/ffmpeg ] || { echo "Butuh ffmpeg"; exit 1; }
[ -d .venv ] || $PY -m venv .venv
[ -n "$LEWATI_PIP" ] || .venv/bin/pip install -r requirements.txt
mkdir -p models
ambil(){ # nama url sha256
  [ -f "models/$1" ] || { echo "Mengunduh $1"; curl -fL --progress-bar -o "models/$1.part" "$2"; mv "models/$1.part" "models/$1"; }
  [ -z "$3" ] || [ "$(shasum -a 256 "models/$1" | cut -d' ' -f1)" = "$3" ] || { echo "$1 rusak. Hapus models/$1 lalu jalankan lagi."; exit 1; }
}
G=https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs
ambil mossformer2_se_48k.pt https://huggingface.co/alibabasglab/MossFormer2_SE_48K/resolve/main/last_best_checkpoint.pt 03692b9f773bbd6bb43b9c5a41f96b1e28affd66e13796b7bec66ad3d8b227c6
ambil denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt $G/denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt 7c1c39191edc34e942ca7f2346ce6b6c0e1208a5f76349ffce6f696bd12910de
ambil denoise_mel_band_roformer_aufr33_sdr_27.9959_config.yaml $G/denoise_mel_band_roformer_aufr33_sdr_27.9959_config.yaml
ambil dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt $G/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt 9262877b87e9ebb0fb808a456b0a411fa677f5df31c8383c1254af531c078970
ambil dereverb_mel_band_roformer_anvuew.yaml $G/dereverb_mel_band_roformer_anvuew.yaml
B="${TUJUAN:-$HOME/Applications}/Unmix Suara.app"; C="$B/Contents"; mkdir -p "$C/MacOS" "$C/Resources"
cp mac/Info.plist "$C/"
.venv/bin/python -c "from PIL import Image; Image.open('mac/ikon.png').save('$C/Resources/icon.icns')"
INC=$(.venv/bin/python -c "import sysconfig as s;print(s.get_path('include'))")
LIB=$(.venv/bin/python -c "import sysconfig as s,os;print(os.path.join(s.get_config_var('PYTHONFRAMEWORKPREFIX') or '',s.get_config_var('LDLIBRARY')))")
ok=
for K in "" $(ls -d /Library/Developer/CommandLineTools/SDKs/MacOSX*.*.sdk(N) | sort -rV); do   # SDK terbaru kadang lebih baru dari kompilatornya
  clang -O1 ${K:+-isysroot} ${K:+$K} -mmacosx-version-min=13.0 -DUNMIX_DIR="\"$D\"" -I"$INC" mac/launcher.c "$LIB" -o "$C/MacOS/unmix" 2>/dev/null && { ok=1; break; }
done
if [ -z "$ok" ]; then   # tanpa kompilator: tetap jalan, tapi di Dock tampil sebagai "Python"
  printf '#!/bin/zsh\nexport PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"\nexec "%s/.venv/bin/python" "%s/app.py" "$@" >> "%s/app.log" 2>&1\n' "$D" "$D" "$D" > "$C/MacOS/unmix"; chmod +x "$C/MacOS/unmix"
fi
codesign --force --deep -s - "$B"; touch "$B"
echo "Selesai: $B"
