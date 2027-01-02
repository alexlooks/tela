import unittest

from pathlib import Path
import sys

if __package__ is None:  # embedded Python (_pth) does not add the script dir
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase1 import BLOCKS, metrics, render_args
from test_phase1 import PERF
from transfer_plan import EXPERT, FULL, LUT, STRIDES, plan_head, runs, simulate


def profile(mask):
    head = "".join(f"{mask >> shift & 0xffffffff:08x}" for shift in range(0, 256, 32))
    for step in range(1, 7):
        for layer in range(2, 38):
            yield f"eval={step} step={step} layer={layer} heads=16 experts=256 masks={head * 16}"


class Transfer(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(EXPERT, 854016)
        self.assertEqual(FULL, 218644480)
        self.assertEqual(list(runs([0, 1, 3, 7], 10, 10)), [(0, 4), (7, 8)])
        active = [0, 1, 32, 64, 65, 255]
        size, count, spans = plan_head(active, 0)
        self.assertEqual(size, len(active) * EXPERT + LUT)
        self.assertEqual(count, 4 * 6 + 2)
        for name, stride in STRIDES.items():
            actual = [i for n, start, end in spans if name == n for i in range(start // stride, end // stride)]
            self.assertEqual(actual, active)
        self.assertEqual(plan_head(active, FULL), (FULL, 1, None))
        self.assertEqual(plan_head([], 0), (LUT, 2, []))

    def test_replay(self):
        summary = simulate(profile(1 << 255), 12, 5, 1)
        self.assertEqual(summary["heads"], 3456)
        self.assertEqual(summary["hits"], 5 * 576)
        self.assertEqual(summary["planned_bytes"], 576 * EXPERT + 3456 * LUT)
        self.assertEqual(summary["cache_bytes"], 576 * EXPERT)
        dense = simulate(profile((1 << 256) - 1), 12, 5, 0)
        self.assertEqual(dense["full_heads"], 3456)
        self.assertEqual(dense["byte_saving_fraction"], 0)
        self.assertEqual(dense["model_planned_s"], dense["model_full_s"])
        for params in [(0, 1, 0), (2, -1, 0), (1, 1, 257)]:
            with self.assertRaises(ValueError):
                simulate([], *params)

    def test_benchmark(self):
        perf = PERF + " magi2_spark=0/6 qtip_chunk=512 qtip_rows=1025"
        for name, block in BLOCKS.items():
            args = render_args(["render"], name, 42, "adapter", "out")
            self.assertEqual(args[args.index("--qtip-block") + 1], block)
            log = perf + f" qtip_selective={int(name == '6-select64')} qtip_block={64 if block == 'auto' else block}"
            self.assertEqual(metrics(log, name)["max_token_chunks"], 3)
        with self.assertRaises(ValueError):
            metrics(perf + " qtip_selective=0 qtip_block=64", "6-dense")
        with self.assertRaises(ValueError):
            render_args(["render", "--qtip-block=64"], "6-dense", 42, "adapter", "out")
        with self.assertRaises(ValueError):
            metrics(perf + " qtip_selective=0 qtip_block=128", "6-block64")


if __name__ == "__main__":
    unittest.main()
