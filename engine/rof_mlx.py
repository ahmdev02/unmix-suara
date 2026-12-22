"""Mel-Band RoFormer di MLX (GPU Apple). Bobot sama dengan versi PyTorch, hanya mesin hitungnya beda."""
import numpy as np, mlx.core as mx, mlx.nn as nn
D = mx.float16

class Rof:
    def __init__(s, sd, freq_indices, bands_per_freq, dims):
        """sd: state_dict torch; dims: banyak nilai real per pita (2*f*2)."""
        g = lambda k, t=D: mx.array(sd[k].float().numpy()).astype(t)
        s.fi = freq_indices; s.nb = bands_per_freq; s.dims = dims; s.L = []
        for i in range(6):
            for j in range(2):
                p = f"layers.{i}.{j}."; q = p + "layers.0."
                s.L.append(dict(n1=g(q + "0.norm.gamma"), qkv=g(q + "0.to_qkv.weight").T, gw=g(q + "0.to_gates.weight").T, gb=g(q + "0.to_gates.bias"), o=g(q + "0.to_out.0.weight").T,
                                f=g(q + "0.rotary_embed.freqs", mx.float32), n2=g(q + "1.net.0.gamma"), a=g(q + "1.net.1.weight").T, ab=g(q + "1.net.1.bias"), b=g(q + "1.net.4.weight").T, bb=g(q + "1.net.4.bias"), n3=g(p + "norm.gamma")))
        s.bs = [(g(f"band_split.to_features.{i}.0.gamma", mx.float32), g(f"band_split.to_features.{i}.1.weight", mx.float32).T, g(f"band_split.to_features.{i}.1.bias", mx.float32)) for i in range(60)]
        # 60 MLP penaksir mask: dua lapis pertama berukuran sama -> dihitung sekaligus
        m = lambda i, k, w: g(f"mask_estimators.0.to_freqs.{i}.0.{k}.{w}", mx.float32)
        s.m1 = (mx.stack([m(i, 0, "weight").T for i in range(60)]), mx.stack([m(i, 0, "bias") for i in range(60)])[:, None])
        s.m2 = (mx.stack([m(i, 2, "weight").T for i in range(60)]), mx.stack([m(i, 2, "bias") for i in range(60)])[:, None])
        s.m3 = [(m(i, 4, "weight").T, m(i, 4, "bias")) for i in range(60)]
        s.fn = mx.compile(s._net)

    @staticmethod
    def rms(x, g):
        y = x.astype(mx.float32); n = mx.rsqrt(mx.maximum(mx.mean(y * y, -1, keepdims=True), 1e-24)); return (y * n).astype(x.dtype) * g

    def tf(s, x, w):
        B, N, C = x.shape; h = s.rms(x, w["n1"]); q, k, v = mx.split((h @ w["qkv"]).reshape(B, N, 3, 8, 64).transpose(2, 0, 3, 1, 4), 3, 0)
        a = mx.arange(N, dtype=mx.float32)[:, None] * w["f"][None]; c, z = mx.cos(a).astype(x.dtype), mx.sin(a).astype(x.dtype)
        def rot(t): u, r = t[..., 0::2], t[..., 1::2]; return mx.stack([u * c - r * z, r * c + u * z], -1).reshape(t.shape)
        o = mx.fast.scaled_dot_product_attention(rot(q[0]), rot(k[0]), v[0], scale=.125)
        o = o * mx.sigmoid(h @ w["gw"] + w["gb"]).transpose(0, 2, 1)[..., None]
        x = x + o.transpose(0, 2, 1, 3).reshape(B, N, 512) @ w["o"]
        x = x + nn.gelu(s.rms(x, w["n2"]) @ w["a"] + w["ab"]) @ w["b"] + w["bb"]
        return s.rms(x, w["n3"])

    def _net(s, x):  # x: T x total -> mask T x total
        out, i = [], 0
        for (g, w, b), d in zip(s.bs, s.dims): out.append(s.rms(x[:, i:i + d], g) @ w + b); i += d
        z = mx.stack(out, 0).astype(D)  # pita x waktu x 384
        for i in range(0, 12, 2): z = s.tf(z, s.L[i]); z = s.tf(z.transpose(1, 0, 2), s.L[i + 1]).transpose(1, 0, 2)
        z = z.astype(mx.float32); z = mx.tanh(z @ s.m1[0] + s.m1[1]); z = mx.tanh(z @ s.m2[0] + s.m2[1]); r = []
        for i, (w, b) in enumerate(s.m3): y = z[i] @ w + b; u, v = mx.split(y, 2, -1); r.append(u * mx.sigmoid(v))
        return mx.concatenate(r, -1)

    def mask(s, feat):
        y = s.fn(mx.array(feat)); mx.eval(y); return np.array(y)
