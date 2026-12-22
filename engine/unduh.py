"""Model AI: tempat simpan, daftar, dan pengunduh (curl bawaan macOS, bisa dilanjutkan kalau terputus)."""
import hashlib, os, shutil, subprocess, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_dev = os.path.join(ROOT, "models")
MODELS = os.environ.get("UNMIX_MODELS") or (_dev if os.path.isdir(_dev) else os.path.expanduser("~/Library/Application Support/Unmix Suara/models"))
_G = "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/"
MOSS, DENOISE, DEREVERB, VR = "mossformer2_se_48k.pt", "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt", "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "UVR-DeEcho-DeReverb.pth"
DAFTAR = {  # nama: (url, ukuran, sha256)
    MOSS: ("https://huggingface.co/alibabasglab/MossFormer2_SE_48K/resolve/main/last_best_checkpoint.pt", 221552019, "03692b9f773bbd6bb43b9c5a41f96b1e28affd66e13796b7bec66ad3d8b227c6"),
    DENOISE: (_G + DENOISE, 913097300, "7c1c39191edc34e942ca7f2346ce6b6c0e1208a5f76349ffce6f696bd12910de"),
    DEREVERB: (_G + DEREVERB, 913107578, "9262877b87e9ebb0fb808a456b0a411fa677f5df31c8383c1254af531c078970"),
    VR: ("https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/" + VR, 223650277, "e644028ec82865dc0fe082bc6fea85a43f7c71cfe375caee2da2d154aa661ee7"),
}
# data kecil yang dicari audio-separator saat memuat model VR; diunduh sekalian supaya gema mono tetap jalan tanpa internet
PENDAMPING = {
    "download_checks.json": "https://raw.githubusercontent.com/TRvlvr/application_data/main/filelists/download_checks.json",
    "vr_model_data.json": "https://raw.githubusercontent.com/TRvlvr/application_data/main/vr_model_data/model_data_new.json",
    "mdx_model_data.json": "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/model_data_new.json",
}
S = dict(jalan=False, galat="", nama=[], stop=False)
_uk = lambda p: os.path.getsize(p) if os.path.exists(p) else 0
jalur = lambda n: os.path.join(MODELS, n)

def kurang(mode="terbaik", gema=False, ch=1):
    n = [MOSS] + ([DENOISE] if mode != "cepat" else []) + (([DEREVERB] if ch == 2 else []) + [VR] if gema else [])
    return [x for x in n if _uk(jalur(x)) != DAFTAR[x][1] or x == VR and not all(_uk(jalur(p)) for p in PENDAMPING)]

def status(nama):
    total = sum(DAFTAR[n][1] for n in nama); ada = sum(min(DAFTAR[n][1], _uk(jalur(n)) or _uk(jalur(n) + ".part")) for n in nama)
    return dict(total=total, ada=ada, jalan=S["jalan"], galat=S["galat"])

def mulai(nama):
    if S["jalan"]: return
    S.update(jalan=True, galat="", nama=nama, stop=False)
    def kerja():
        try:
            os.makedirs(MODELS, exist_ok=True); st = status(nama); sisa = st["total"] - st["ada"]
            if shutil.disk_usage(MODELS).free < sisa + 1e9: raise RuntimeError(f"Ruang disk kurang. Butuh {(sisa + 1e9) / 1e9:.1f} GB kosong.")
            for n, url in PENDAMPING.items() if VR in nama else []:
                if not _uk(jalur(n)) and subprocess.run(["/usr/bin/curl", "-fsSL", "--retry", "3", "-o", jalur(n), url]).returncode: raise RuntimeError("Unduhan terputus. Periksa internet, lalu coba lagi.")
            for n in nama:
                url, uk, sha = DAFTAR[n]; p = jalur(n)
                if _uk(p) == uk: continue
                if _uk(p + ".part") < uk:
                    c = subprocess.Popen(["/usr/bin/curl", "-fsSL", "--retry", "3", "-C", "-", "-o", p + ".part", url], stderr=subprocess.PIPE, text=True)
                    while c.poll() is None:
                        if S["stop"]: c.terminate(); c.wait(); return
                        time.sleep(.2)
                    if c.returncode: raise RuntimeError("Unduhan terputus. Periksa internet, lalu coba lagi. " + c.stderr.read().strip()[-120:])
                h = hashlib.sha256()
                with open(p + ".part", "rb") as f:
                    while b := f.read(1 << 22): h.update(b)
                if h.hexdigest() != sha: os.remove(p + ".part"); raise RuntimeError("Berkas model rusak saat diunduh. Coba lagi.")
                os.replace(p + ".part", p)
        except Exception as e: S["galat"] = str(e)[:300]
        finally: S["jalan"] = False
    threading.Thread(target=kerja, daemon=True).start()
