"""Salin paket yang benar-benar dimuat app (plus dist-info/lisensinya) ke folder tujuan. Jalankan dari akar repo."""
import os, shutil, sys, importlib.metadata as md
sys.path.insert(0, os.getcwd())
import numpy as np, scipy.ndimage, scipy.signal, soundfile, webview, webview.platforms.cocoa, webview.dom
from engine import core, proyek
x = np.random.default_rng(0).standard_normal((2, 48000)).astype("f") * .1
core.denoise(x); core.run_rof("dereverb", x); core._dereverb_mono(x[:1])
T = sys.argv[1]; P = {}
for m in list(sys.modules.values()):
    f = getattr(m, "__file__", None) or ""
    if "site-packages/" in f: r, t = f.split("site-packages/", 1); P[t.split("/")[0]] = r + "site-packages/" + t.split("/")[0]
for r in {os.path.dirname(p) for p in P.values()}:                       # paket pendamping berisi pustaka C
    for n in ("_soundfile_data", "mlx", "_cffi_backend.cpython-313-darwin.so"):
        if os.path.exists(f"{r}/{n}"): P.setdefault(n, f"{r}/{n}")
ab = shutil.ignore_patterns("__pycache__", "tests", "include", "*.a", "*.h", "*.cmake")
for n, p in P.items(): shutil.copytree(p, f"{T}/{n}", ignore=ab, dirs_exist_ok=True) if os.path.isdir(p) else shutil.copy2(p, T)
D = md.packages_distributions(); atas = {n.split(".")[0] for n in P}
for d in {d for n in atas for d in D.get(n, [])}:
    p = str(md.distribution(d)._path); shutil.copytree(p, f"{T}/{os.path.basename(p)}", dirs_exist_ok=True)
print(len(P), "paket")
