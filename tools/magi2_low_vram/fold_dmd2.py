"""Experimental DMD2 v3 strength 1.0 fold into a new MAGI-2 QTIP checkpoint."""

import argparse
import json
import numpy as np

from tensor_file import Source, rewrite

QUANT = np.frombuffer(b'{"format":"int8_rowwise","convrot":true,"convrot_groupsize":256}', 'u1')


def rotate(a):
    x = a.reshape(-1, 4, 4, 4, 4)
    for axis in range(1, 5):
        x = x.sum(axis=axis, keepdims=True) - 2 * np.flip(x, axis)
    return x.reshape(a.shape) / 16


def e4m3(x):
    if np.any((x & 127) == 127):
        raise ValueError("nonfinite FP8 scale")
    exp = (x >> 3 & 15).astype('i4')
    mant = (x & 7).astype('f4') / 8 + (exp != 0)
    return np.ldexp(mant, np.maximum(1, exp) - 7) * np.where(x >> 7, -1, 1).astype('f4')


def fold_matrix(packed, cb, rel, channel, a, b):
    indices = np.stack((packed & 15, packed >> 4), axis=-1).reshape(len(b), -1, 16)
    base = np.rint(cb[indices] * e4m3(rel)[:, :, None]).clip(-127, 127)
    w = base.reshape(len(b), -1) * channel[:, None] + b @ rotate(a)
    if not np.isfinite(w).all():
        raise ValueError("nonfinite fold")
    scale = np.maximum(np.abs(w).max(axis=1), 1e-20) / 127
    return np.rint(w / scale[:, None]).clip(-127, 127).astype('i1'), scale


def fold(model, lora, output, dry=False):
    src, adapter = Source(model), Source(lora)
    md = adapter.meta
    if (md.get("model"), md.get("version"), md.get("method")) != ("magi2", "v3", "dmd2_4step") or float(md["lora_alpha"]) != 32:
        raise ValueError("expected MAGI-2 DMD2 v3 rank/alpha 32")
    stems = sorted(k[:-7] for k in adapter.spec if k.endswith(".lora_A"))
    if len(stems) != 144 or len(adapter.spec) != 288 or not any(k.endswith(".weight_codebook_qtip") for k in src.spec):
        raise ValueError("expected 144 adapters and a QTIP base")
    spec = src.spec.copy()
    replacements = {}
    pending = {}

    def merge(k):
        def bf16(suffix):
            return (adapter.read(k + suffix).astype('<u4') << 16).view('<f4')
        weight, pending[k] = fold_matrix(
            src.read(k + ".weight").view('u1'), src.read(k + ".weight_codebook"),
            src.read(k + ".weight_s_rel"), src.read(k + ".weight_s_channel"),
            bf16(".lora_A"), bf16(".lora_B"))
        return weight

    for k in stems:
        rows, half = spec[k + ".weight"][1]
        cols = half * 2
        q = json.loads(src.read(k + ".comfy_quant").tobytes())
        if (q.get("format") != "asym_w4a8_int8" or q.get("group_size") != 16 or
                q.get("convrot_groupsize") != 256 or not q.get("convrot", True) or cols % 256 or
                adapter.spec[k + ".lora_A"] != ("BF16", (32, cols)) or
                adapter.spec[k + ".lora_B"] != ("BF16", (rows, 32)) or
                spec[k + ".weight"][0] != "I8" or k + ".weight_scale" in spec or
                spec.pop(k + ".weight_s_rel") != ("F8_E4M3", (rows, cols // 16)) or
                spec.pop(k + ".weight_codebook") != ("F32", (16,)) or
                spec.pop(k + ".weight_s_channel") != ("F32", (rows,))):
            raise ValueError(f"unsupported dense matrix {k}")
        # Keep each new scale immediately after its weight, retaining one matrix at a time.
        for suffix, desc, fn in [
            (".weight", ("I8", (rows, cols)), lambda name=k: merge(name)),
            (".weight_scale", ("F32", (rows,)), lambda name=k: pending.pop(name)),
            (".comfy_quant", ("U8", QUANT.shape), lambda: QUANT),
        ]:
            spec.pop(k + suffix, None)
            spec[k + suffix] = desc
            replacements[k + suffix] = fn
    return rewrite(src, output, src.meta, spec, replacements, dry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("lora")
    parser.add_argument("output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print("144 adapters, output bytes", fold(args.base, args.lora, args.output, args.dry_run))
