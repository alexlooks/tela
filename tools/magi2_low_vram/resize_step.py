"""Experimental two-resolution Euler sampling via MAGI-2 step checkpoints."""

import argparse
import math
import numpy as np

from tensor_file import Source, rewrite


def coordinates(old, new):
    pos = ((np.arange(new) + .5) * old / new - .5).clip(0, old - 1)
    lo = pos.astype(int)
    t = (pos - lo).astype('f4')
    return lo, (lo + 1).clip(max=old - 1), t, (1 - t)**2 + t**2


def upscale(video, h, w, sigma, seed):
    y0, y1, ty, vy = coordinates(video.shape[-2], h)
    x0, x1, tx, vx = coordinates(video.shape[-1], w)
    # Approximate variance loss under the independent-noise assumption.
    extra = sigma * np.sqrt(np.maximum(0, 1 - vy[:, None] * vx))
    out = np.empty((*video.shape[:2], h, w), dtype='f4')
    rng = np.random.default_rng(seed)
    for src, dst in zip(video.reshape(-1, *video.shape[-2:]), out.reshape(-1, h, w)):
        rows = src[y0] * (1 - ty[:, None]) + src[y1] * ty[:, None]
        dst[:] = rows[:, x0] * (1 - tx) + rows[:, x1] * tx
        dst += rng.standard_normal(dst.shape, dtype='f4') * extra
    return out


def resize(path, output, width, height, seed):
    src = Source(path)
    md = src.meta.copy()
    step = int(md["step"])
    if (md["family"] != "magi2" or md["sampler"] != "euler" or int(md["total_steps"]) != 6
            or not 0 < step < 6 or set(src.spec) - {"video_xt", "audio_xt"}):
        raise ValueError("expected intermediate MAGI-2 Euler 6-step checkpoint")
    dtype, (c, t, h, w) = src.spec["video_xt"]
    if (dtype != "F32" or c != 48 or min(t, h, w) < 1 or int(md["height"]) != h * 16 or int(md["width"]) != w * 16
            or height % 16 or width % 16 or height <= h * 16 or width * h != height * w):
        raise ValueError("expected same-aspect upscale at stride 16")

    def sigma(index, shift):
        u = 1 - index / 6
        return shift * u / (1 + (shift - 1) * u)

    for key in ("v", "a"):
        shift = float(md["shift_" + key])
        if not 0 < shift < math.inf or not math.isclose(
                float(md["sigma_" + key]), sigma(step - 1, shift), abs_tol=1e-4):
            raise ValueError("expected standard full-denoise schedule")
    # Stored sigma describes the step just evaluated. The saved latent has advanced.
    next_sigma = sigma(step, float(md["shift_v"]))
    md.update(width=str(width), height=str(height))
    spec = src.spec.copy()
    spec["video_xt"] = "F32", (c, t, height // 16, width // 16)
    rewrite(src, output, md, spec, {
        "video_xt": lambda: upscale(src.read("video_xt"), height // 16, width // 16, next_sigma, seed)
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    resize(args.input, args.output, args.width, args.height, args.seed)
