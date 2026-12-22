import json, os, secrets, sys, threading, site
if os.environ.get('UNMIX_SITE'): site.addsitedir(os.environ['UNMIX_SITE'])
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
from engine.proyek import Proyek
from engine import unduh
P = None; TOK = secrets.token_urlsafe(16); WIN = None

def buka(path):
    global P
    baru = Proyek(path); lama, P = P, baru
    if lama: lama.tutup()
    return info()

def info():
    if not P: return {"ada": False}
    return dict(ada=True, nama=os.path.basename(P.path), n=P.n, ch=P.ch, siap=P.siap, status=P.status, maju=P.maju, galat=P.galat, undo=len(P.undo))

class H(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def kirim(s, b, t="application/octet-stream", c=200):
        if isinstance(b, (dict, bool)): b, t = json.dumps(b).encode(), "application/json"
        s.send_response(c); s.send_header("Content-Type", t); s.send_header("Content-Length", str(len(b))); s.send_header("Cache-Control", "no-store"); s.end_headers()
        try: s.wfile.write(b)
        except BrokenPipeError: pass
    def _do(s, body):
        u = urlparse(s.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if q.get("t") != TOK: return s.kirim(b"", c=403)
        r = u.path
        try:
            if r == "/": return s.kirim(open(f"{ROOT}/ui.html", "rb").read(), "text/html; charset=utf-8")
            if r == "/info": return s.kirim(info())
            if r == "/buka": return s.kirim(buka(json.loads(body)["path"]))
            if r in ("/model", "/unduh"):
                n = unduh.S["nama"] if unduh.S["jalan"] else unduh.kurang(q.get("mode", "terbaik"), q.get("gema") == "1", P.ch if P else 1)
                if r == "/unduh": unduh.mulai(n)
                return s.kirim(unduh.status(n))
            if r == "/unduhstop": unduh.S["stop"] = True; return s.kirim({"ok": True})
            if not P: return s.kirim({"galat": "Belum ada berkas."}, c=400)
            I = lambda k: int(float(q[k]))
            if r == "/spec": return s.kirim(P.spec(I("a"), I("b"), min(2400, I("w")), min(900, I("h"))))
            if r == "/puncak": return s.kirim(P.puncak())
            if r == "/pcm": return s.kirim(P.pcm(I("a"), I("b"), [float(v) for v in q["g"].split(",")], q.get("asli") == "1"))
            if r == "/unmix":
                j = json.loads(body)
                if unduh.kurang(j["mode"], j["gema"], P.ch): raise ValueError("Model untuk mode ini belum diunduh.")
                P.unmix(j["mode"], j["gema"]); return s.kirim(info())
            if r == "/stop": P._stop = True; return s.kirim(info())
            if r == "/pindah":
                m = np.frombuffer(body, np.uint8).reshape(I("h"), I("w")) / 255
                return s.kirim({"ok": P.pindah(I("a"), I("b"), m, [int(v) for v in q["asal"].split(",") if v], I("ke")), **info()})
            if r == "/undo": return s.kirim({"ok": P.batal(), **info()})
            if r == "/ekspor": j = json.loads(body); return s.kirim({"folder": P.ekspor(j["folder"], j["gain"])})
            s.kirim(b"", c=404)
        except Exception as e:
            if not isinstance(e, ValueError): import traceback; traceback.print_exc()
            s.kirim({"galat": str(e)[:300]}, c=500)
    def do_GET(s): s._do(b"")
    def do_POST(s): s._do(s.rfile.read(int(s.headers.get("Content-Length", 0))))

class Api:
    def pilih(s):
        import webview
        r = WIN.create_file_dialog(webview.FileDialog.OPEN, file_types=("Audio dan video (*.wav;*.mp3;*.m4a;*.aac;*.flac;*.aif;*.aiff;*.ogg;*.mp4;*.mov;*.mkv;*.mxf)", "Semua (*.*)"))
        return r[0] if r else None
    def folder(s):
        import webview
        r = WIN.create_file_dialog(webview.FileDialog.FOLDER, directory=os.path.dirname(P.path)); return (r if isinstance(r, str) else r[0]) if r else None
    def finder(s, d):
        import subprocess
        if os.path.isdir(d): subprocess.run(["open", d])

def main():
    global WIN
    srv = ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("UNMIX_PORT", 0))), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/?t={TOK}"
    a = [x for x in sys.argv[1:] if os.path.isfile(x)]
    if a: buka(a[0])
    if a and "--mulai" in sys.argv: P.unmix("terbaik", "--gema" in sys.argv)
    if "--server" in sys.argv: print(url, flush=True); threading.Event().wait()
    import webview
    from webview.dom import DOMEventHandler
    WIN = webview.create_window("Unmix Suara", url, js_api=Api(), width=1320, height=820, min_size=(980, 620), background_color="#15171a")
    def drop(e):
        f = [x.get("pywebviewFullPath") for x in e["dataTransfer"]["files"]]
        if f and f[0]: WIN.evaluate_js(f"bukaPath({json.dumps(f[0])})")
    def siap(): WIN.dom.document.events.drop += DOMEventHandler(drop, True, True)
    webview.start(siap)

if __name__ == "__main__": main()
