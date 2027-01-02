from pathlib import Path
import sys
import tempfile
import unittest

if __package__ is None:  # embedded Python (_pth) does not add the script dir
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase1 import metrics, render_args
from routes import analyze
from test_phase1 import PERF

try:
    import numpy as np
except ImportError:
    np = None
else:
    from fold_dmd2 import e4m3, fold, fold_matrix, rotate
    from resize_step import resize
    from tensor_file import Source, rewrite


class Routes(unittest.TestCase):
    def test_replay(self):
        lines = [f"eval={i} step={i} layer=2 heads=2 experts=33 masks={m}0000000100000000"
                 for i, m in enumerate(["0000000100000001", "0000000200000001"], 1)]
        result = analyze(lines, [0, 3], range(2, 3), 2)
        self.assertEqual(result["total"]["reuse"], 2 / 3)
        self.assertEqual(result["lru_hit_rate"], {0: 0, 3: 2 / 6})
        for bad in (lines[:1], lines[::-1], [lines[0][:-1], lines[1]], lines * 2):
            with self.assertRaises(ValueError):
                analyze(bad, [], range(2, 3), 2)

    def test_profile(self):
        log = "".join(f"[moe_route] eval={step} step={step} layer={layer} heads=16 experts=256 masks={'f'*1024}\n"
                      for step in range(1, 7) for layer in range(2, 38))
        perf = PERF + " magi2_spark=0/6 qtip_selective=0"
        total = metrics(log + perf, "6-routes")["routes"]
        self.assertEqual(total["active"], 6 * 36 * 4096)
        self.assertEqual(total["reuse"], 1)
        with self.assertRaises(ValueError):
            metrics(log[:2000] + perf, "6-routes")

    def test_sweep(self):
        args = render_args(["render"], "6-spark30", 42, "x", "v")
        self.assertEqual(args[args.index("--spark-topk") + 1], "0.3")
        log = PERF + " magi2_spark=4/6 qtip_selective=0"
        self.assertEqual(metrics(log, "6-spark30")["spark_forwards"], 4)
        with self.assertRaises(ValueError):
            metrics(log, "6-select")
        with self.assertRaises(ValueError):
            render_args(["render", "--spark=off"], "6-dense", 42, "x", "v")


@unittest.skipIf(np is None, "install numpy for checkpoint tests")
class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.empty = self.path / "empty"
        self.empty.write_bytes((8).to_bytes(8, "little") + b"{}      ")
        self.output = self.path / "out"

    def fixture(self, name, md, arrays):
        spec = {k: (dt, a.shape) for k, (dt, a) in arrays.items()}
        dst = self.path / name
        rewrite(Source(self.empty), dst, md, spec, {k: lambda a=a: a for k, (_, a) in arrays.items()})
        return dst

    def test_resize(self):
        md = dict(family="magi2", sampler="euler", total_steps="6", step="1", shift_v="7",
                  shift_a="3", sigma_v="1", sigma_a="1", width="64", height="32")
        audio = np.arange(6, dtype="f4")
        source = self.fixture("step", md, {"video_xt": ("F32", np.ones((48, 3, 2, 4), "f4")),
                                            "audio_xt": ("F32", audio)})
        resize(source, self.output, 128, 64, 42)
        resize(source, self.path / "other", 128, 64, 42)
        self.assertEqual(self.output.read_bytes(), (self.path / "other").read_bytes())
        result = Source(self.output)
        self.assertEqual(result.read("video_xt").shape, (48, 3, 4, 8))
        np.testing.assert_array_equal(result.read("audio_xt"), audio)
        with self.assertRaises(FileExistsError):
            resize(source, self.output, 128, 64, 42)
        with self.assertRaises(ValueError):
            resize(source, self.output, 128, 80, 42)

    def test_failure_cleanup(self):
        with self.assertRaises(ValueError):
            rewrite(Source(self.empty), self.output, {}, {"x": ("F32", (2,))},
                    {"x": lambda: np.zeros(1, "f4")})
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.path.glob("*.partial")))

    def test_decode(self):
        a = np.arange(256, dtype="f4")[None, :]
        np.testing.assert_array_equal(rotate(rotate(a)), a)
        np.testing.assert_array_equal(e4m3(np.array([1, 56, 126, 184], 'u1')), [1/512, 1, 448, -1])
        w, scale = fold_matrix(np.full((1, 128), 0x21, 'u1'), np.arange(16, dtype="f4"),
                               np.full((1, 16), 56, 'u1'), np.ones(1, "f4"), a, np.zeros((1, 1), "f4"))
        np.testing.assert_allclose(w[0, :2] * scale, [1, 2], atol=.008)

    def test_full_fold(self):
        quant = b'{"format":"asym_w4a8_int8","group_size":16,"convrot_groupsize":256}'
        expert = np.arange(256, dtype='u1')
        base = {"moe.weight_codebook_qtip": ("U8", expert)}
        adapter = {}
        for i in range(144):
            k = f"layer{i}"
            base[k + ".comfy_quant"] = "U8", np.frombuffer(quant, 'u1')
            base[k + ".weight"] = "I8", np.zeros((1, 128), 'i1')
            base[k + ".weight_codebook"] = "F32", np.zeros(16, 'f4')
            base[k + ".weight_s_channel"] = "F32", np.ones(1, 'f4')
            base[k + ".weight_s_rel"] = "F8_E4M3", np.zeros((1, 16), 'u1')
            adapter[k + ".lora_A"] = "BF16", np.full((32, 256), 0x3f80, '<u2')
            adapter[k + ".lora_B"] = "BF16", np.full((1, 32), 0x3f80, '<u2')
        md = dict(model="magi2", version="v3", method="dmd2_4step", lora_alpha="32")
        args = self.fixture("model", {}, base), self.fixture("lora", md, adapter), self.output
        size = fold(*args, dry=True)
        self.assertFalse(self.output.exists())
        self.assertEqual(fold(*args), size)
        result = Source(self.output)
        np.testing.assert_array_equal(result.read("moe.weight_codebook_qtip"), expert)
        np.testing.assert_allclose(result.read("layer143.weight") * result.read("layer143.weight_scale"), 32)


if __name__ == "__main__":
    unittest.main()
