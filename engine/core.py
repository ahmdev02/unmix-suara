"""Mesin unmix: rekaman berisik -> Suara + Noise + Gema (jumlahnya persis sama dengan aslinya)."""
import math, os, gc, warnings
import numpy as np, torch, yaml
import torch.nn.functional as F
from scipy.signal import resample_poly
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
SR = 48000
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class Batal(Exception):
    pass

# ---------- fitur Kaldi (setara torchaudio.compliance.kaldi.fbank) ----------
_mel = {}
def _melbank(n_mels=60, nfft=2048, sr=SR, lo=20.0):
    if "b" not in _mel:
        m = lambda f: 1127.0 * np.log(1 + f / 700.0)
        a, b = m(lo), m(sr / 2); d = (b - a) / (n_mels + 1)
        mf = m(np.arange(nfft // 2) * sr / nfft)[None]
        l = a + np.arange(n_mels)[:, None] * d
        w = np.maximum(0, np.minimum((mf - l) / d, (l + 2 * d - mf) / d))
        _mel["b"] = torch.tensor(np.pad(w, ((0, 0), (0, 1))), dtype=torch.float32)
    return _mel["b"]

def fbank(x, dither=1.0):
    fr = x.unfold(0, 1920, 384)
    if dither:
        g = torch.Generator().manual_seed(7)
        fr = fr + dither * torch.randn(fr.shape, generator=g)
    fr = fr - fr.mean(1, keepdim=True)
    fr = fr - 0.97 * torch.cat([fr[:, :1], fr[:, :-1]], 1)
    fr = fr * torch.hamming_window(1920, periodic=False)
    p = torch.fft.rfft(fr, 2048).abs() ** 2
    return torch.log(torch.clamp(p @ _melbank().T, min=torch.finfo(torch.float32).eps))

def deltas(f):  # f: T x M
    k = torch.arange(-2, 3, dtype=f.dtype).view(1, 1, 5) / 10.0
    y = F.pad(f.T[:, None], (2, 2), mode="replicate")
    return F.conv1d(y, k)[:, 0].T

def _rotary(emb, q):
    a = torch.arange(q.shape[-2], device=q.device).float()[:, None] * emb.freqs.float()[None]
    c, s = a.cos(), a.sin(); u, v = q[..., 0::2], q[..., 1::2]
    return torch.stack((u * c - v * s, v * c + u * s), -1).flatten(-2).to(q.dtype)

# ---------- model ----------
_cache = {}
def load(name):
    if name in _cache: return _cache[name]
    if name == "moss":
        from .mossnet.mossformer2_se_wrapper import TestNet
        net = TestNet()
        sd = torch.load(f"{MODELS}/mossformer2_se_48k.pt", map_location="cpu", weights_only=True)
        sd = sd.get("model", sd)
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        own = net.state_dict()
        if not any(k in own for k in sd):
            sd = {k.replace("model.", "", 1): v for k, v in sd.items()}
    else:
        import audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer as mbr
        mbr._rotate_queries_or_keys = _rotary      # versi pustaka salah hitung -> model jadi bisu
        MelBandRoformer = mbr.MelBandRoformer
        class L(yaml.SafeLoader): pass
        L.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))
        ck, cf = {"denoise": ("denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt", "denoise_mel_band_roformer_aufr33_sdr_27.9959_config.yaml"),
                  "dereverb": ("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "dereverb_mel_band_roformer_anvuew.yaml")}[name]
        net = MelBandRoformer(**yaml.load(open(f"{MODELS}/{cf}"), L)["model"])
        sd = torch.load(f"{MODELS}/{ck}", map_location="cpu", weights_only=True)
        sd = sd.get("state_dict", sd)
    miss = net.load_state_dict(sd, strict=False)
    bad = [k for k in miss.missing_keys if "inv_freq" not in k and "freqs" not in k]
    if bad: raise RuntimeError(f"bobot {name} tidak cocok: {bad[:4]} (+{len(bad)})")
    _cache[name] = net.eval().to(DEV)
    return _cache[name]

def _chunks(n, size, hop):
    s = 0
    while True:
        yield s, min(n, s + size)
        if s + size >= n: break
        s += hop

def _ola(x, size, over, fn, tick=None):
    """Potong bertumpang-tindih, sambung dengan crossfade."""
    n = x.shape[-1]; out = np.zeros_like(x); w = np.zeros(n, np.float32)
    L = list(_chunks(n, size, size - over))
    ramp = np.sin(np.linspace(0, math.pi / 2, over, dtype=np.float32)) ** 2
    for i, (a, b) in enumerate(L):
        y = fn(x[:, a:b]); g = np.ones(b - a, np.float32); k = min(over, b - a)
        if a > 0: g[:k] = ramp[:k]
        if b < n: g[-k:] = np.minimum(g[-k:], ramp[::-1][-k:])
        out[:, a:b] += y * g; w[a:b] += g
        if tick: tick((i + 1) / len(L))
    return out / np.maximum(w, 1e-6)

@torch.no_grad()
def run_moss(x, tick=None):
    """x: C x N @48k. Mask dihitung dari jumlah kanal supaya posisi stereo tidak goyang."""
    net = load("moss"); win = torch.hamming_window(1920, periodic=False)
    def fn(seg):
        n = seg.shape[1]; P = 1920
        pad = P + (384 - (n + 2 * P - 1920) % 384) % 384
        s = np.pad(seg, ((0, 0), (P, pad)))
        s = torch.from_numpy(s.astype(np.float32)) * 32768.0
        f = fbank(s.mean(0)); d = deltas(f); feat = torch.cat([f, d, deltas(d)], 1)[None].to(DEV)
        mask = net(feat)[-1].float().cpu().permute(2, 1, 0)[..., 0]
        S = torch.stft(s, 1920, 384, 1920, window=win, center=False, return_complex=True)
        T = min(S.shape[-1], mask.shape[-1]); S = S[..., :T] * mask[:, :T]
        fr = torch.fft.irfft(S.transpose(1, 2), 1920) * win
        y = torch.zeros(s.shape); ww = torch.zeros(s.shape[1])
        idx = torch.arange(1920)[None] + 384 * torch.arange(T)[:, None]
        for c in range(s.shape[0]): y[c].index_put_((idx,), fr[c], accumulate=True)
        ww.index_put_((idx,), (win ** 2).expand(T, -1), accumulate=True)
        return ((y / ww.clamp(min=1e-4))[:, P:P + n] / 32768.0).numpy()
    return _ola(x, 10 * SR, SR, fn, tick)

_mlx = {}
def _rof_mlx(name):
    """Versi MLX (1,8x lebih cepat, hasil sama). None kalau MLX tidak tersedia -> pakai PyTorch."""
    if name not in _mlx:
        try:
            from .rof_mlx import Rof
            asal = name in _cache; net = load(name); sd = {k: v.cpu() for k, v in net.state_dict().items()}
            dims = [sd[f"band_split.to_features.{i}.0.gamma"].shape[0] for i in range(60)]
            _mlx[name] = Rof(sd, net.freq_indices.cpu(), net.num_bands_per_freq.cpu().repeat_interleave(2)[:, None].clamp(min=1e-8), dims)
            if not asal: del net, _cache[name]; gc.collect(); DEV.type == "mps" and torch.mps.empty_cache()
        except Exception as e:
            print("MLX tidak dipakai:", repr(e)[:200]); _mlx[name] = None
    return _mlx[name]

def _jalan_mlx(r, X):
    w = torch.hann_window(2048); S = torch.stft(X, 2048, 441, window=w, return_complex=True)
    K = S.permute(1, 0, 2).reshape(2050, -1)
    m = r.mask(torch.view_as_real(K[r.fi]).permute(1, 0, 2).reshape(K.shape[1], -1).numpy())
    M = torch.view_as_complex(torch.from_numpy(m).reshape(m.shape[0], -1, 2).contiguous()).T
    Y = K * (torch.zeros_like(K).index_add_(0, r.fi, M) / r.nb)
    return torch.istft(Y.reshape(1025, 2, -1).permute(1, 0, 2), 2048, 441, window=w).numpy()

ROF_OV = 2.0  # detik tumpang-tindih antar potongan 8 dtk

@torch.no_grad()
def run_rof(name, x, tick=None, ov=None):
    r = _rof_mlx(name); net = None if r else load(name); C = x.shape[0]
    def fn(seg):
        n = seg.shape[1]
        if np.abs(seg).max() < 1e-6: return seg          # senyap digital: tidak perlu dihitung
        s = resample_poly(seg, 147, 160, axis=1).astype(np.float32)
        m = s.shape[1]; full = 352800
        s = np.pad(s, ((0, 0), (0, full - m))) if m < full else s[:, :full]
        if C == 1: s = np.repeat(s, 2, 0)
        X = torch.from_numpy(s)
        y = _jalan_mlx(r, X) if r else net(X[None].to(DEV))[0].float().cpu().numpy()
        y = np.pad(y, ((0, 0), (0, max(0, full - y.shape[1]))))[:, :m]
        if C == 1: y = y.mean(0, keepdims=True)
        y = resample_poly(y, 160, 147, axis=1).astype(np.float32)[:, :n]
        return np.pad(y, ((0, 0), (0, n - y.shape[1])))
    return _ola(x, 8 * SR, int((ov or ROF_OV) * SR), fn, tick)

# ---------- gabungan ----------
def _gabung(x, m, z):
    """>10 kHz dari MossFormer2; saat jeda ikut model yang lebih senyap (toleransi 6 dB)."""
    n, h = 2048, 512; W = torch.hann_window(n); N = x.shape[1]
    st = lambda v: torch.stft(torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)), n, h, window=W, return_complex=True)
    M, Z = st(m), st(z)
    xo = torch.sigmoid((torch.arange(n // 2 + 1) * SR / n - 10000) / 400)[:, None]
    Z = Z * (1 - xo) + M * xo
    sm = lambda A: F.avg_pool2d(A[:, None], (9, 5), 1, (4, 2), count_include_pad=False)[:, 0]
    r = 20 * torch.log10((sm(M.abs()) + 1e-6) / (sm(Z.abs()) + 1e-6))
    return torch.istft(Z * 10 ** ((r + 6).clamp(max=0) / 20), n, h, window=W, length=N).numpy()

def denoise(x, mode="terbaik", tick=None, a=None):
    """x: C x N @48k -> suara tanpa noise. a: keluaran run_moss(x) kalau sudah pernah dihitung."""
    t = tick or (lambda p: None)
    if x.shape[1] < 4096 or np.abs(x).max() < 1e-6: return np.zeros_like(x)
    a = run_moss(x, lambda p: t(p if mode == "cepat" else .15 * p)) if a is None else a
    if mode == "cepat": return a
    b = run_rof("denoise", x, lambda p: t(.15 + .7 * p))
    return _gabung(x, a, run_moss(b, lambda p: t(.85 + .15 * p)))

def _dereverb_mono(x):
    """Model VR (sudah ada di Mac) untuk mono; model Roformer hanya bekerja pada beda kiri-kanan."""
    import tempfile, soundfile as sf, logging
    from audio_separator.separator import Separator
    with tempfile.TemporaryDirectory() as d:
        sf.write(f"{d}/x.wav", np.repeat(x[:1], 2, 0).T, SR, subtype="FLOAT")
        if "vr" not in _cache:
            s = Separator(model_file_dir=os.path.expanduser("~/.cache/audio-separator-models"), output_dir=d, output_format="WAV",
                          log_level=logging.ERROR, normalization_threshold=1.0)
            s.load_model("UVR-DeEcho-DeReverb.pth"); _cache["vr"] = s
        s = _cache["vr"]; s.output_dir = d; s.model_instance.output_dir = d
        pk = max(1e-9, float(np.abs(x).max()))
        f = [q for q in s.separate(f"{d}/x.wav") if "No Reverb" in q][0]
        y, sr = sf.read(os.path.join(d, os.path.basename(f)), dtype="float32"); y = y.mean(1)
    if sr != SR: y = resample_poly(y, 160, 147).astype(np.float32)
    y = np.pad(y[:x.shape[1]], (0, max(0, x.shape[1] - len(y))))
    return np.repeat(y[None], x.shape[0], 0)

def dereverb(x, tick=None):
    if np.abs(x).max() < 1e-6: return x.copy()
    if x.shape[0] == 2 and np.std(x[0] - x[1]) > .05 * np.std(x): return run_rof("dereverb", x, tick)
    return _dereverb_mono(x)

def proses(src, suara, noise, gema, mode="terbaik", pakai_gema=False, tick=None, awal=None):
    """src & layer: array/memmap N x C. Dikerjakan per 60 dtk supaya file panjang aman di memori."""
    N = src.shape[0]; size, ov = 60 * SR, 2 * SR; L = list(_chunks(N, size, size - ov)); ramp = np.linspace(0, 1, ov, dtype=np.float32)[:, None]
    ps = pd = None
    if mode != "cepat" and awal:                       # hasil sementara (Cepat) untuk seluruh rekaman dulu
        gema[:] = 0; e = None
        for i, (a, b) in enumerate(L):
            m = run_moss(np.ascontiguousarray(src[a:b].T, dtype=np.float32), None).T.copy()
            if i: k = min(ov, b - a); r = ramp[:k]; m[:k] = e[:k] * (1 - r) + m[:k] * r
            e = m[-ov:].copy(); suara[a:b] = m; noise[a:b] = src[a:b] - m
            if tick: tick(.15 * (i + 1) / len(L))
        awal(); ekor = None; t0_ = .15
    else: t0_ = 0
    for i, (a, b) in enumerate(L):
        x = np.ascontiguousarray(src[a:b].T, dtype=np.float32); q = .8 if pakai_gema else 1
        t = lambda p: tick and tick(t0_ + (1 - t0_) * (i + p) / len(L))
        m0 = None
        if t0_:
            m0 = np.array(suara[a:b]).T.copy()
            if ekor is not None: k = min(ov, b - a); m0[:, :k] = ekor[:, :k]
            ekor = m0[:, -ov:].copy()
        w = denoise(x, mode, lambda p: t(p * q), m0); dry = dereverb(w, lambda p: t(q + p * (1 - q))) if pakai_gema else w
        w, dry = w.T, dry.T
        if i:
            k = min(ov, b - a); r = ramp[:k]
            w = w.copy(); dry = dry.copy(); w[:k] = ps[:k] * (1 - r) + w[:k] * r; dry[:k] = pd[:k] * (1 - r) + dry[:k] * r
        ps, pd = w[-ov:].copy(), dry[-ov:].copy()
        suara[a:b] = dry; gema[a:b] = w - dry; noise[a:b] = src[a:b] - w
        t(1)

def free():
    _cache.clear(); gc.collect()
    if DEV.type == "mps": torch.mps.empty_cache()
