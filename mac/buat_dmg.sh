#!/bin/zsh
# Bungkus app mandiri + DMG. Jalankan setelah pasang.sh (butuh .venv dan model untuk melacak paket).
set -e
cd "${0:A:h:h}"; V=${1:-1.0}; O=${2:-$PWD/build}; B="$O/dmg/Unmix Suara.app"; C="$B/Contents"; R="$C/Resources"
rm -rf "$O"; mkdir -p "$C/MacOS" "$R/py/lib" "$R/app"
FW=$(.venv/bin/python -c "import sys;print(sys.base_prefix)"); L=lib/python3.13
rsync -a --exclude __pycache__ --exclude /test --exclude /idlelib --exclude /tkinter --exclude /turtledemo --exclude /ensurepip --exclude /site-packages --exclude '/config-*' --exclude '_tkinter*' --exclude '_test*' "$FW/$L/" "$R/py/$L/"
cp "$FW/Python" "$R/py/Python"; cp "$FW"/lib/lib*.dylib "$R/py/lib/" 2>/dev/null || true
mkdir -p "$R/py/$L/site-packages"; .venv/bin/python mac/paket.py "$R/py/$L/site-packages" 2>/dev/null | tail -1
# pip memasang MLX khusus macOS mesin ini; untuk dibagikan pakai versi macOS 14
S="$R/py/$L/site-packages"; MV=$(.venv/bin/python -c "import importlib.metadata as m;print(m.version('mlx'))"); W=vendor_dl/mlx14
ls $W/mlx-$MV-*.whl $W/mlx_metal-$MV-*.whl >/dev/null 2>&1 || .venv/bin/python -m pip download -q --no-deps --only-binary=:all: --platform macosx_14_0_arm64 --python-version 3.13 -d $W mlx==$MV mlx-metal==$MV
rm -rf "$S"/mlx "$S"/mlx-*.dist-info "$S"/mlx_metal-*.dist-info; for w in $W/mlx{-,_metal-}$MV-*.whl; do unzip -qo "$w" -d "$S"; done; rm -rf "$S/mlx/include"
cp -R app.py unmix_cli.py ui.html engine LICENSE "$R/app/"; find "$R" -name __pycache__ -prune -exec rm -rf {} +
sed "s#<string>1.0</string>#<string>$V</string>#g; s#<string>13.0</string>#<string>14.0</string>#" mac/Info.plist > "$C/Info.plist"
.venv/bin/python -c "from PIL import Image; Image.open('mac/ikon.png').save('$R/icon.icns')"
for K in "" $(ls -d /Library/Developer/CommandLineTools/SDKs/MacOSX*.*.sdk(N) | sort -rV); do
  clang -O1 -arch arm64 ${K:+-isysroot} ${K:+$K} -mmacosx-version-min=14.0 -I"$FW/include/python3.13" mac/launcher.c "$FW/Python" -Wl,-headerpad_max_install_names -o "$C/MacOS/unmix" 2>/dev/null && break
done
# semua rujukan ke Python di /Library diarahkan ke dalam app
N='@executable_path/../Resources/py'
find "$B" -type f \( -name '*.so' -o -name '*.dylib' -o -name Python -o -name unmix \) -print0 | while IFS= read -r -d '' f; do
  for l in $(otool -L "$f" | awk '{print $1}' | grep "^/Library/Frameworks/Python.framework" | sort -u); do
    b=${l:t}; [ "$b" = Python ] && t="$N/Python" || t="$N/lib/$b"; install_name_tool -change "$l" "$t" "$f" 2>/dev/null; [ "$b" = "${f:t}" ] && install_name_tool -id "$t" "$f" 2>/dev/null || true
  done
done
KOM=(.venv/bin/python -W ignore -m compileall -q -j 4 --invalidation-mode unchecked-hash -s "$R" -p /)
$KOM "$R/app"                                  # kode app sendiri: gagal kompilasi = berhenti
$KOM "$R/py/$L" >/dev/null 2>&1 || true        # pustaka luar: boleh ada berkas contoh yang tak terkompilasi
find "$B" -type f \( -name '*.so' -o -name '*.dylib' -o -name Python \) -print0 | xargs -0 -P 6 -n 20 codesign --force -s - 2>/dev/null
codesign --force -s - "$B"; codesign --verify --strict "$B" && echo "tanda tangan sah"
baru=$(find "$B" -type f \( -name '*.so' -o -name '*.dylib' -o -name Python -o -name unmix \) -print0 | xargs -0 -n1 vtool -show-build 2>/dev/null | awk '/minos/ && $2+0>14')
[ -z "$baru" ] || { echo "Ada berkas yang butuh macOS lebih baru dari 14:"; echo "$baru" | sort | uniq -c; exit 1; }
ln -s /Applications "$O/dmg/Applications"; du -sh "$B"
[ -n "$TANPA_DMG" ] || { hdiutil create -quiet -volname "Unmix Suara" -srcfolder "$O/dmg" -format ULFO -ov "$O/Unmix-Suara-$V.dmg"; ls -lh "$O"/*.dmg; }
