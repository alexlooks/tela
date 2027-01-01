"""Bounded-memory safetensors rewriting for MAGI-2 experiments."""

import json
import math
import os
import tempfile
from pathlib import Path
import shutil

import numpy as np

DTYPES = {"F32": "<f4", "BF16": "<u2", "I8": "i1", "U8": "u1", "F8_E4M3": "u1"}


def size(dtype, shape):
    if any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("invalid tensor dimensions")
    return math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize


class Source:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError("bad header size")
            header = json.loads(f.read(length))
        self.meta = header.pop("__metadata__", {})
        self.start = length + 8
        self.spec = {}
        self.offset = {}
        cursor = 0
        for name, item in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"]):
            dtype, shape = item["dtype"], tuple(item["shape"])
            self.spec[name] = dtype, shape
            self.offset[name] = self.start + cursor
            end = cursor + size(dtype, shape)
            if item["data_offsets"] != [cursor, end]:
                raise ValueError(f"bad offsets for {name}")
            cursor = end
        if self.start + cursor != self.path.stat().st_size:
            raise ValueError("file length mismatch")

    def read(self, key):
        dtype, shape = self.spec[key]
        with self.path.open("rb") as f:
            f.seek(self.offset[key])
            return np.fromfile(f, DTYPES[dtype], math.prod(shape)).reshape(shape)


def rewrite(src, dst, meta, spec, replacements, dry=False):
    header = {"__metadata__": meta}
    cursor = 0
    for key, (dtype, shape) in spec.items():
        end = cursor + size(dtype, shape)
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[cursor, end])
        cursor = end
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    required = cursor + 8 + len(data)
    if dry:
        return required
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    if shutil.disk_usage(dst.parent).free < required:
        raise ValueError(f"need {required} free bytes")
    with src.path.open("rb") as f:
        out = tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".partial", delete=False)
        tmp = Path(out.name)
        try:
            with out:
                out.write(len(data).to_bytes(8, "little") + data)
                for key, (dtype, shape) in spec.items():
                    if key in replacements:
                        arr = replacements[key]()
                        if arr.shape != shape or arr.dtype != np.dtype(DTYPES[dtype]):
                            raise ValueError(f"bad replacement for {key}")
                        arr.tofile(out)
                        del arr
                    else:
                        f.seek(src.offset[key])
                        remaining = size(dtype, shape)
                        while remaining:
                            buf = f.read(min(8 << 20, remaining))
                            if not buf:
                                raise EOFError(key)
                            out.write(buf)
                            remaining -= len(buf)
            if tmp.stat().st_size != required:
                raise ValueError("incomplete output")
            # Publish only complete files, without replacing a concurrent writer.
            if os.name == "nt":
                tmp.rename(dst)
            else:
                os.link(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
    return required
