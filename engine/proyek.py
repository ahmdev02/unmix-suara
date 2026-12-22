"""Satu rekaman terbuka: berkas asli + 3 layer, spektrogram, pindah antar-layer, ekspor."""
import os, re, shutil, subprocess, tempfile, threading, atexit
import numpy as np, soundfile as sf
from . import core
SR = core.SR; NAMA = ["Suara", "Noise", "Gema"]
_lok = os.path.expanduser("~/.local/bin/ffmpeg")
FF = None if os.environ.get("UNMIX_TANPA_FFMPEG") else shutil.which("ffmpeg") or (_lok if os.path.exists(_lok) else None)

def bersihkan():
    """Hapus folder kerja milik proses unmix yang sudah mati (nama: unmix_<pid>_xxxx)."""
    import glob
    for d in glob.glob(os.path.join(tempfile.gettempdir(), "unmix_*_*")):
        try: os.kill(int(os.path.basename(d).split("_")[1]), 0)
        except ProcessLookupError: shutil.rmtree(d, True)
        except (ValueError, PermissionError): pass

class Proyek:
    def __init__(s, path):
        bersihkan(); s.path = path; s.dir = tempfile.mkdtemp(prefix=f"unmix_{os.getpid()}_"); atexit.register(shutil.rmtree, s.dir, True)
        s.lock = threading.RLock(); s.undo = []; s.siap = False; s.maju = 0.0; s.status = "kosong"; s.galat = ""; s._stop = False
        raw = f"{s.dir}/asli.f32"; (s._ffmpeg if FF else s._macos)(raw)
        s.asli = np.memmap(raw, np.float32, "r").reshape(-1, s.ch); s.n = len(s.asli)
        s.lay = [np.memmap(f"{s.dir}/{i}.f32", np.float32, "w+", shape=s.asli.shape) for i in range(3)]

    def _ffmpeg(s, raw):
        info = subprocess.run([FF, "-hide_banner", "-i", s.path], capture_output=True, text=True).stderr
        m = re.search(r"Audio:.*", info)
        if not m: raise ValueError("Berkas ini tidak punya audio yang bisa dibaca.")
        s.ch = 1 if re.search(r"\bmono\b", m[0]) else 2
        p = subprocess.run([FF, "-v", "error", "-y", "-i", s.path, "-map", "0:a:0", "-vn", "-ac", str(s.ch), "-ar", str(SR), "-f", "f32le", raw], capture_output=True, text=True)
        if p.returncode or not os.path.getsize(raw): raise ValueError("Gagal membaca audio: " + p.stderr[-300:])

    def _macos(s, raw):
        """Tanpa ffmpeg: pembaca audio bawaan macOS (wav, mp3, m4a, aac, flac, aif, mp4, mov)."""
        m = re.search(r"Data format:\s+(\d+) ch", subprocess.run(["/usr/bin/afinfo", s.path], capture_output=True, text=True).stdout)
        if not m: raise ValueError("Format ini tidak bisa dibaca macOS. Pasang ffmpeg untuk membuka MKV, MXF, atau OGG.")
        s.ch = min(2, int(m[1])); caf = f"{s.dir}/x.caf"
        p = subprocess.run(["/usr/bin/afconvert", "-f", "caff", "-d", f"LEF32@{SR}", "-c", str(s.ch), "--src-complexity", "bats", s.path, caf], capture_output=True, text=True)
        if p.returncode: raise ValueError("Gagal membaca audio: " + (p.stderr or p.stdout)[-300:])
        with sf.SoundFile(caf) as f, open(raw, "wb") as o:
            for b in f.blocks(SR * 30, dtype="float32", always_2d=True): o.write(b.tobytes())
        os.remove(caf)

    def tutup(s):
        s._stop = True; shutil.rmtree(s.dir, True)

    def unmix(s, mode, gema):
        if s.status == "jalan": return
        s.status, s.maju, s._stop, s.siap, s.galat = "jalan", 0, False, False, ""; s.undo.clear()
        def tick(p):
            s.maju = p
            if s._stop: raise core.Batal()
        def kerja():
            try:
                core.proses(s.asli, *s.lay, mode=mode, pakai_gema=gema, tick=tick, awal=lambda: setattr(s, "siap", True)); s.siap, s.status = True, "selesai"
            except core.Batal: s.status = "berhenti" if s.siap else "kosong"
            except Exception as e:
                import traceback; traceback.print_exc(); s.galat, s.status = str(e)[:300], "galat"
        threading.Thread(target=kerja, daemon=True).start()

    # --- gambar ---
    @staticmethod
    def skala(h, lo=50.0, hi=SR / 2):
        m = lambda f: 2595 * np.log10(1 + f / 700); return 700 * (10 ** (np.linspace(m(lo), m(hi), h + 1) / 2595) - 1)

    def spec(s, a, b, w, h):
        N = 2048; W = np.hanning(N).astype(np.float32); W /= W.sum() / 2; sub = min(4, max(1, int((b - a) / w / 512)))
        c = (a + (np.arange(w * sub) + .5) * (b - a) / (w * sub)).astype(np.int64) - N // 2
        idx = np.clip(c[:, None] + np.arange(N), 0, s.n - 1); luar = (c + N // 2 >= s.n) | (c + N // 2 < 0)
        e = s.skala(h) / SR * N; lo = np.floor(e[:-1]).astype(int); hi = np.maximum(lo + 1, np.ceil(e[1:]).astype(int)); out = []
        for src in ([s.asli] + (s.lay if s.siap else [])):
            x = np.asarray(src[idx.ravel()]).mean(1).reshape(idx.shape); P = np.abs(np.fft.rfft(x * W, axis=1)); P[luar] = 0
            P = P.reshape(w, sub, -1).max(1); R = np.stack([P[:, l:min(k, N // 2 + 1)].max(1) for l, k in zip(lo, hi)])
            out.append(np.clip((20 * np.log10(R + 1e-7) + 110) / 100 * 255, 0, 255).astype(np.uint8)[::-1])
        return np.stack(out).tobytes()

    def puncak(s, w=1600):
        st = max(1, s.n // (w * 24)); x = np.abs(s.asli[::st]).max(1); k = max(1, len(x) // w); x = x[:len(x) // k * k].reshape(-1, k).max(1)
        return np.clip(x * 255, 0, 255).astype(np.uint8).tobytes()

    def pcm(s, a, b, gain, asli):
        a, b = max(0, a), min(s.n, b)
        if b <= a: return b""
        y = np.array(s.asli[a:b]) if asli or not s.siap else sum(np.asarray(l[a:b]) * g for l, g in zip(s.lay, gain) if g > 0) 
        if np.isscalar(y): y = np.zeros((b - a, s.ch), np.float32)
        return y.astype(np.float32).tobytes()

    # --- pindah antar-layer ---
    def pindah(s, a, b, mask, asal, tujuan):
        """mask: h x w (0..1) di rentang a..b pada skala frekuensi layar. Jumlah semua layer tidak berubah."""
        from scipy.ndimage import gaussian_filter
        asal = [i for i in asal if i != tujuan]
        if not s.siap or s.status == "jalan" or not asal or not mask.any(): return False
        n, H = 2048, 512; h, w = mask.shape; mask = mask[::-1]; pad = 2 * n
        kol = np.where(mask.any(0))[0]; sel = (b - a) / w
        A = int(max(0, a + kol[0] * sel - pad)); B = int(min(s.n, a + (kol[-1] + 1) * sel + pad))
        if B - A < n: return False
        W = core.torch.hann_window(n)
        T = (B - A) // H + 1; tt = ((A + np.arange(T) * H - a) / sel).astype(int); ff = np.searchsorted(s.skala(h), np.arange(n // 2 + 1) * SR / n) - 1
        ok = np.outer((ff >= 0), (tt >= 0) & (tt < w)); G = mask[np.clip(ff, 0, h - 1)][:, np.clip(tt, 0, w - 1)] * ok
        G = core.torch.from_numpy(gaussian_filter(G.astype(np.float32), (1.0, .8)))
        with s.lock:
            s.undo.append((A, B, [np.array(l[A:B]) for l in s.lay])); s.undo = s.undo[-30:]
            for i in asal:
                x = core.torch.from_numpy(np.array(s.lay[i][A:B]).T.copy())
                X = core.torch.stft(x, n, H, window=W, return_complex=True); p = core.torch.istft(X * G[:, :X.shape[-1]], n, H, window=W, length=B - A).numpy().T
                s.lay[i][A:B] -= p; s.lay[tujuan][A:B] += p
        return True

    def batal(s):
        with s.lock:
            if not s.undo: return False
            A, B, L = s.undo.pop()
            for l, v in zip(s.lay, L): l[A:B] = v
            return True

    # --- ekspor ---
    def ekspor(s, folder, gain):
        base = os.path.splitext(os.path.basename(s.path))[0]; d = os.path.join(folder, f"{base} UNMIX"); i = 2
        while os.path.exists(d): d = os.path.join(folder, f"{base} UNMIX {i}"); i += 1
        os.makedirs(d); ada = [i for i in range(3) if np.abs(s.lay[i][::97]).max() > 0]
        fs = {k: sf.SoundFile(os.path.join(d, f"{base} - {NAMA[k]}.wav"), "w", SR, s.ch, subtype="FLOAT") for k in ada}
        mix = sf.SoundFile(os.path.join(d, f"{base} - Hasil.wav"), "w", SR, s.ch, subtype="FLOAT")
        with s.lock:
            for a in range(0, s.n, SR * 20):
                seg = [np.asarray(l[a:a + SR * 20]) for l in s.lay]
                for k, f in fs.items(): f.write(seg[k])
                mix.write(sum(x * np.float32(g) for x, g in zip(seg, gain)))
        for f in [*fs.values(), mix]: f.close()
        return d
