"""unmix BERKAS [--cepat] [--gema] [--ke FOLDER]  -> folder '<nama> UNMIX' berisi layer WAV"""
import os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
a = sys.argv[1:]
if not a or a[0].startswith("-"): sys.exit(__doc__)
from engine.proyek import Proyek; from engine import core
p = Proyek(os.path.abspath(a[0])); t = time.time()
core.proses(p.asli, *p.lay, mode="cepat" if "--cepat" in a else "terbaik", pakai_gema="--gema" in a, tick=lambda q: print(f"\r{q*100:3.0f}%", end="", flush=True)); p.siap = True
print("\n" + p.ekspor(a[a.index("--ke") + 1] if "--ke" in a else os.path.dirname(p.path), [1, 0, 0]), f"({time.time()-t:.0f} dtk untuk {p.n/48000:.0f} dtk audio)")
